"""Boundary, transformation and leakage checks for Issue #5."""

import contextlib
import copy
import hashlib
import io
from pathlib import Path
import unittest
import warnings

import nbformat
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data import FEATURES, NUMERICAL, SOURCE_SHA256, load_exploration_data
from src.preprocessing import (
    IQRClipper, NormalizeFeatures, ScaledKNNImputer,
    SelectivePowerTransformer, build_preprocessor,
)

ROOT = Path(__file__).resolve().parents[1]


class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y, cls.boundary = load_exploration_data(ROOT)

    def test_split_matches_eda_notebook(self):
        notebook = nbformat.read(ROOT / "notebooks/01_exploration.ipynb", 4)
        split_cell = next(c for c in notebook.cells if c.cell_type == "code"
                          and "raw_target = raw_df" in c.source)
        raw = pd.read_csv(ROOT / "data/raw/chronic_kidney_disease.csv")
        namespace = dict(raw_df=raw, np=np, train_test_split=train_test_split,
                         feature_columns=FEATURES)
        with contextlib.redirect_stdout(io.StringIO()):
            exec(split_cell.source, namespace)
        for partition in ["exploration_indices", "holdout_indices"]:
            np.testing.assert_array_equal(
                self.boundary[partition], namespace[partition]
            )
        self.assertEqual(self.x.shape, (320, 24))
        self.assertTrue(self.x.index.equals(self.y.index))
        self.assertTrue(set(self.x.index).isdisjoint(
            self.boundary["holdout_indices"]
        ))
        self.assertNotIn("class", self.x)

    def test_normalization_copies_and_preserves_unknowns(self):
        x = self.x.copy()
        row = x.index[0]
        x.loc[row, "dm"] = "\tno "
        x.loc[row, "cad"] = "unrecognized"
        before = x.copy(deep=True)
        result = NormalizeFeatures().fit_transform(x)
        self.assertEqual(result.loc[row, "dm"], "no")
        self.assertEqual(result.loc[row, "cad"], "unrecognized")
        pd.testing.assert_frame_equal(x, before)
        pd.testing.assert_frame_equal(result.isna(), x.isna())

    def test_invalid_domains_and_empty_training_features_fail(self):
        for feature, value in [("al", 1.5), ("su", 9), ("sg", 1.1)]:
            x = self.x.copy()
            x.loc[x.index[0], feature] = value
            with self.subTest(feature=feature), self.assertRaises(ValueError):
                build_preprocessor().fit(x)
        for feature in ["sc", "rbc", "al"]:
            x = self.x.copy()
            x[feature] = np.nan
            with self.subTest(feature=feature), self.assertRaisesRegex(
                ValueError, feature
            ):
                build_preprocessor().fit(x)

    def test_all_options_produce_finite_named_features(self):
        snapshot = self.x.copy(deep=True)
        for imputation in ["mean", "median", "knn"]:
            for categorical in ["most_frequent", "constant"]:
                for encoding in ["ordinal", "onehot"]:
                    with self.subTest(
                        imputation=imputation, categorical=categorical,
                        encoding=encoding,
                    ):
                        p = build_preprocessor(
                            numerical_imputation=imputation,
                            categorical_imputation=categorical,
                            encoding=encoding, add_indicators=True,
                            scaler="robust", transform="yeo-johnson",
                            outliers="iqr",
                        )
                        values = clone(p).fit_transform(self.x, self.y)
                        fitted = p.fit(self.x, self.y)
                        self.assertEqual(values.shape[0], 320)
                        self.assertTrue(np.isfinite(values).all())
                        self.assertEqual(values.shape[1],
                                         len(fitted.get_feature_names_out()))
        pd.testing.assert_frame_equal(self.x, snapshot)

    def test_indicators_missing_and_unseen_categories(self):
        p = build_preprocessor(add_indicators=True,
                               categorical_imputation="constant").fit(self.x)
        validation = self.x.iloc[:2].copy()
        validation.loc[:, "cad"] = "new-category"
        validation.loc[:, "al"] = np.nan
        values = p.transform(validation)
        names = p.get_feature_names_out()
        mask = np.array([name.startswith("missing__") for name in names])
        self.assertEqual(mask.sum(), 24)
        np.testing.assert_array_equal(values[:, mask], validation.isna())
        index = list(names).index("ordinal__al")
        np.testing.assert_array_equal(values[:, index], [-1, -1])
        cad_mask = np.array([
            name.startswith("categorical__cad_") for name in names
        ])
        self.assertFalse(values[:, cad_mask].any())
        self.assertEqual(values.shape[1], p.transform(self.x).shape[1])
        self.assertTrue(np.isfinite(values).all())

    def test_mean_median_are_training_only(self):
        strategies = [("mean", np.nanmean), ("median", np.nanmedian)]
        for strategy, function in strategies:
            p = build_preprocessor(numerical_imputation=strategy).fit(self.x)
            numeric = p.named_steps["columns"].named_transformers_["numerical"]
            expected = function(self.x[NUMERICAL], axis=0)
            np.testing.assert_allclose(numeric["impute"].statistics_, expected)
            statistics = numeric["impute"].statistics_.copy()
            validation = self.x.iloc[:3].copy()
            validation["sc"] = 1e6
            p.transform(validation)
            np.testing.assert_array_equal(statistics,
                                          numeric["impute"].statistics_)

    def test_scaled_knn_matches_reference_and_original_units(self):
        train = np.array([[1, 100], [2, 200], [3, np.nan], [4, 400.]])
        valid = np.array([[2.5, np.nan], [np.nan, 300], [np.nan, np.nan]])
        scaler = StandardScaler().fit(train)
        reference = KNNImputer(n_neighbors=2).fit(scaler.transform(train))
        expected = scaler.inverse_transform(
            reference.transform(scaler.transform(valid))
        )
        p = ScaledKNNImputer(n_neighbors=2).fit(train)
        np.testing.assert_allclose(p.transform(valid), expected)
        np.testing.assert_allclose(p.transform(train)[:, 0], train[:, 0])
        means = p.distance_scaler_.mean_.copy()
        p.transform(np.array([[10000., 50000.]]))
        np.testing.assert_array_equal(means, p.distance_scaler_.mean_)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            named = ScaledKNNImputer(n_neighbors=2).fit(pd.DataFrame(train))
            np.testing.assert_allclose(
                named.transform(pd.DataFrame(valid)), expected
            )

    def test_clipping_and_power_do_not_fit_validation(self):
        train = np.array([[1., 2, 3], [2, 2, 4], [3, 2, 6], [4, 2, 9]])
        clip = IQRClipper().fit(train)
        before = copy.deepcopy(clip)
        result = clip.transform([[100., 100., np.nan]])
        self.assertEqual(result[0, 0], clip.upper_[0])
        self.assertEqual(result[0, 1], 100.)  # Zero IQR passes through.
        self.assertTrue(np.isnan(result[0, 2]))
        np.testing.assert_array_equal(before.upper_, clip.upper_)
        power = SelectivePowerTransformer(columns=(0, 1, 2)).fit(train)
        lambdas = {
            k: v.lambdas_.copy() for k, v in power.transformers_.items()
        }
        transformed = power.transform([[100., 2, 100.]])
        self.assertEqual(transformed[0, 1], 2.)
        for k, value in lambdas.items():
            np.testing.assert_array_equal(
                value, power.transformers_[k].lambdas_
            )

    def test_final_scaler_is_training_only(self):
        scalers = [("standard", "mean_"), ("robust", "center_")]
        for scaler, attribute in scalers:
            p = build_preprocessor(scaler=scaler).fit(self.x)
            numeric = p["columns"].named_transformers_["numerical"]
            fitted = getattr(numeric["scale"], attribute).copy()
            validation = self.x.iloc[:2].copy()
            validation["bgr"] = 100000.
            p.transform(validation)
            np.testing.assert_array_equal(fitted,
                                          getattr(numeric["scale"], attribute))

    def test_source_integrity(self):
        path = ROOT / "data/raw/chronic_kidney_disease.csv"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         SOURCE_SHA256)


if __name__ == "__main__":
    unittest.main()
