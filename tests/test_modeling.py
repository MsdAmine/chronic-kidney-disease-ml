"""Protocol, fold isolation and metric checks for Issue #7."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.data import FEATURES, load_exploration_data
from src.modeling import (
    MODEL_ORDER, build_folds, build_models, evaluate_models,
    score_predictions, select_candidate,
)
from src.preprocessing import NormalizeFeatures

ROOT = Path(__file__).resolve().parents[1]


class ReversedClasses(ClassifierMixin, BaseEstimator):
    """Exercise CKD probability selection independently of class order."""

    def __init__(self, probability=0.5):
        self.probability = probability

    def fit(self, x, y):
        self.classes_ = np.array([1, 0])
        return self

    def predict_proba(self, x):
        return np.tile([self.probability, 1 - self.probability], (len(x), 1))


class ModelingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y, cls.boundary = load_exploration_data(ROOT)
        cls.folds = build_folds(cls.x, cls.y)
        cls.results, cls.oof = evaluate_models(
            cls.x, cls.y, build_models(), cls.folds
        )

    def test_partition_and_shared_folds(self):
        self.assertEqual(self.x.columns.tolist(), FEATURES)
        self.assertNotIn('class', self.x)
        self.assertTrue(set(self.x.index).isdisjoint(
            self.boundary['holdout_indices']
        ))
        expected = list(StratifiedKFold(
            n_splits=5, shuffle=True, random_state=42
        ).split(self.x, self.y))
        for (train, valid), (et, ev) in zip(self.folds, expected):
            np.testing.assert_array_equal(train, et)
            np.testing.assert_array_equal(valid, ev)
            self.assertEqual(self.y.iloc[valid].value_counts().to_dict(),
                             {1: 40, 0: 24})
        np.testing.assert_array_equal(
            np.sort(np.concatenate([v for _, v in self.folds])), np.arange(320)
        )
        self.assertEqual(self.results.groupby('model').size().tolist(), [5]*4)

    def test_fresh_factories_and_fixed_parameters(self):
        first, second = build_models(), build_models()
        self.assertEqual(tuple(first), MODEL_ORDER)
        for name in MODEL_ORDER:
            self.assertIsNot(first[name]['preprocess'],
                             second[name]['preprocess'])
            p = first[name]['preprocess']
            self.assertFalse(hasattr(p['normalize'], 'n_features_in_'))
            branches = p['columns'].transformers
            numeric = branches[0][1]
            self.assertEqual(numeric['impute'].strategy, 'median')
            self.assertEqual(numeric['scale'].__class__.__name__,
                             'StandardScaler')
            self.assertEqual(numeric['clip'], 'passthrough')
            self.assertEqual(numeric['power'], 'passthrough')
            categorical = next(b[1] for b in branches if b[0] == 'categorical')
            self.assertEqual(categorical['impute'].strategy, 'constant')
            self.assertEqual(len(branches), 3)
        self.assertEqual(first['Logistic Regression']['classifier'].C, 1)
        self.assertEqual(first['Logistic Regression']['classifier'].max_iter,
                         5000)
        self.assertEqual(first['KNN']['classifier'].n_neighbors, 5)
        self.assertEqual(first['KNN']['classifier'].p, 2)
        self.assertEqual(first['Random Forest']['classifier'].n_estimators, 100)
        for name in ['Logistic Regression', 'Decision Tree', 'Random Forest']:
            self.assertEqual(first[name]['classifier'].random_state, 42)

    def test_fits_and_transforms_are_fold_local(self):
        fit_original = NormalizeFeatures.fit
        transform_original = NormalizeFeatures.transform
        fits, validation_calls = [], []
        allowed = {
            tuple(self.x.iloc[t].index): tuple(self.x.iloc[v].index)
            for t, v in self.folds
        }
        case = self

        def audited_fit(instance, x, y=None):
            indices = tuple(x.index)
            case.assertIn(indices, allowed)
            case.assertTrue(x.index.equals(y.index))
            pd.testing.assert_series_equal(y, case.y.loc[x.index])
            instance.audit_train = indices
            instance.audit_valid = allowed[indices]
            fits.append(indices)
            return fit_original(instance, x, y)

        def audited_transform(instance, x):
            indices = tuple(x.index)
            case.assertIn(indices, [instance.audit_train, instance.audit_valid])
            case.assertEqual(x.columns.tolist(), FEATURES)
            if indices == instance.audit_valid:
                validation_calls.append(indices)
            return transform_original(instance, x)

        snapshot_x, snapshot_y = self.x.copy(deep=True), self.y.copy(deep=True)
        with patch.object(NormalizeFeatures, 'fit', audited_fit), \
                patch.object(NormalizeFeatures, 'transform', audited_transform):
            models = build_models()
            repeated, oof = evaluate_models(self.x, self.y, models, self.folds)
        self.assertEqual(fits, list(allowed)*4)
        self.assertEqual(validation_calls, list(allowed.values())*4)
        columns = [c for c in repeated if c not in
                   ['fit_seconds', 'predict_seconds']]
        pd.testing.assert_frame_equal(repeated[columns], self.results[columns])
        for name in MODEL_ORDER:
            np.testing.assert_array_equal(oof[name]['probabilities'],
                                          self.oof[name]['probabilities'])
            self.assertFalse(hasattr(models[name]['classifier'], 'classes_'))
        pd.testing.assert_frame_equal(self.x, snapshot_x)
        pd.testing.assert_series_equal(self.y, snapshot_y)

    def test_metrics_against_manual_example(self):
        scores = score_predictions(
            [0, 0, 1, 1], [0, 1, 0, 1], [0.1, 0.8, 0.2, 0.9]
        )
        for metric in ['f1', 'recall', 'precision', 'balanced_accuracy']:
            self.assertEqual(scores[metric], 0.5)
        self.assertEqual(scores['roc_auc'], 0.75)
        for count in ['tn', 'fp', 'fn', 'tp']:
            self.assertEqual(scores[count], 1)

    def test_probability_class_order_and_threshold(self):
        for probability in [0.7, 0.5, 0.3]:
            results, oof = evaluate_models(
                self.x, self.y,
                {'reversed': Pipeline([('classifier', ReversedClasses(
                    probability=probability
                ))])}, self.folds,
            )
            np.testing.assert_array_equal(
                oof['reversed']['probabilities'], np.full(320, probability)
            )
            np.testing.assert_array_equal(
                oof['reversed']['predictions'],
                np.full(320, int(probability >= 0.5))
            )
            self.assertTrue(results['recall'].eq(
                int(probability >= 0.5)
            ).all())

    def test_oof_aggregates_and_warnings(self):
        self.assertEqual(len(self.results), 20)
        self.assertTrue(self.results['warnings'].eq('').all())
        for name in MODEL_ORDER:
            probabilities = self.oof[name]['probabilities']
            predictions = self.oof[name]['predictions']
            self.assertEqual(probabilities.shape, (320,))
            self.assertTrue(np.isfinite(probabilities).all())
            self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())
            scores = score_predictions(self.y, predictions, probabilities)
            rows = self.results.loc[self.results['model'].eq(name)]
            for count in ['tn', 'fp', 'fn', 'tp']:
                self.assertEqual(scores[count], rows[count].sum())
            self.assertEqual(rows[['tn', 'fp', 'fn', 'tp']].sum().sum(), 320)

    def test_invalid_inputs_and_folds_fail(self):
        with self.assertRaises(ValueError):
            evaluate_models(self.x.assign(target=self.y), self.y,
                            build_models(), self.folds)
        with self.assertRaises(ValueError):
            evaluate_models(self.x, self.y.iloc[::-1],
                            build_models(), self.folds)
        with self.assertRaises(ValueError):
            evaluate_models(self.x, self.y, build_models(), [self.folds[0]]*5)

    def test_candidate_ranking_and_exact_ties(self):
        rows = pd.DataFrame({'model': list(MODEL_ORDER),
                             'f1': [1., 1., 1., 1.], 'recall': [1., 1., 1., 1.]})
        self.assertEqual(select_candidate(rows), 'Logistic Regression')
        rows.loc[1, 'f1'] = 0.9
        rows.loc[0, 'recall'] = 0.9
        self.assertEqual(select_candidate(rows), 'Decision Tree')


if __name__ == '__main__':
    unittest.main()
