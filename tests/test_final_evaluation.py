"""Selection and holdout safeguards; no tests evaluate the real holdout."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.data import FEATURES, load_exploration_data
from src.final_evaluation import (
    C_VALUES, build_final_pipeline, evaluate_once, prepare_configuration,
    search_development, select_regularization,
)
from src.modeling import build_folds
from src.preprocessing import NormalizeFeatures

ROOT = Path(__file__).resolve().parents[1]


class FinalEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / 'reports').mkdir()
        self.config = {'selected_C': 1.0, 'threshold': 0.5}
        self.config_path = self.root / 'reports/final_model_config.json'
        self.config_path.write_text(json.dumps(self.config), encoding='utf-8')
        self.x = pd.DataFrame(np.zeros((320, 24)), columns=FEATURES)
        self.y = pd.Series([0, 1]*160)
        self.boundary = {'exploration_indices': np.arange(320),
                         'holdout_indices': np.arange(320, 400)}
        self.hx = pd.DataFrame(np.zeros((80, 24)), columns=FEATURES,
                               index=np.arange(320, 400))
        self.hy = pd.Series([0, 1]*40, index=self.hx.index)
        self.pipeline = Mock()
        self.pipeline.classes_ = np.array([1, 0])
        self.pipeline.predict_proba.return_value = np.tile(
            [[0.1, 0.9], [0.9, 0.1]], (40, 1)
        )

    def run_fake(self):
        return evaluate_once(self.root, self.config, self.x, self.y,
                             self.boundary)

    def test_selection_threshold_recall_and_ties(self):
        r = pd.DataFrame({'C': C_VALUES, 'f1': [.9, .9, .9, .9],
                          'recall': [.9, .9, .9, .9]})
        self.assertEqual(select_regularization(r), 1)
        r.loc[0, 'f1'] = .905
        self.assertEqual(select_regularization(r), 1)
        r.loc[0, 'f1'] = .91
        self.assertEqual(select_regularization(r), .01)
        r.loc[0, 'recall'] = .89
        self.assertEqual(select_regularization(r), 1)
        r.loc[:, 'f1'] = [.92, .92, .9, .92]
        r.loc[:, 'recall'] = [.91, .92, .9, .92]
        self.assertEqual(select_regularization(r), .1)
        r.loc[:, 'f1'] = 1.
        r.loc[:, 'recall'] = 1.
        self.assertEqual(select_regularization(r), 1)

    def test_factories_change_only_c(self):
        baseline = build_final_pipeline(1)
        for c in C_VALUES:
            pipeline = build_final_pipeline(c)
            expected = baseline['classifier'].get_params()
            expected['C'] = c
            self.assertEqual(pipeline['classifier'].get_params(), expected)
            self.assertEqual(repr(pipeline['preprocess']),
                             repr(baseline['preprocess']))
        with self.assertRaises(ValueError):
            build_final_pipeline(100)

    def test_freeze_fit_marker_prediction_and_replay_order(self):
        events = []
        def fit(x, y):
            self.assertEqual(json.loads(self.config_path.read_text()), self.config)
            pd.testing.assert_frame_equal(x, self.x)
            pd.testing.assert_series_equal(y, self.y)
            events.append('fit')
        self.pipeline.fit.side_effect = fit
        def load(root, boundary):
            state = json.loads((root/'reports/final_evaluation.json').read_text())
            self.assertEqual(state['status'], 'started')
            self.assertEqual(events, ['fit'])
            events.append('load')
            return self.hx, self.hy
        with patch('src.final_evaluation.build_final_pipeline', return_value=self.pipeline), \
                patch('src.final_evaluation._load_holdout', side_effect=load) as loader:
            saved = self.run_fake()
            self.assertEqual(saved['confusion_matrix'], [[40, 0], [0, 40]])
            for metric in ['f1', 'recall', 'precision', 'balanced_accuracy', 'roc_auc']:
                self.assertEqual(saved['metrics'][metric], 1)
            self.assertEqual(self.pipeline.predict_proba.call_count, 1)
            self.assertEqual(loader.call_count, 1)
            state_path = self.root/'reports/final_evaluation.json'
            before = state_path.read_bytes()
            self.assertEqual(self.run_fake(), saved)
            self.assertEqual(state_path.read_bytes(), before)
            self.assertEqual(loader.call_count, 1)
            self.assertEqual(self.pipeline.fit.call_count, 1)
            self.assertEqual(self.pipeline.predict_proba.call_count, 1)

    def test_interruption_never_retries(self):
        with patch('src.final_evaluation.build_final_pipeline', return_value=self.pipeline), \
                patch('src.final_evaluation._load_holdout', side_effect=RuntimeError('interrupted')) as loader:
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                self.run_fake()
            with self.assertRaisesRegex(RuntimeError, 'no retry'):
                self.run_fake()
            self.assertEqual(loader.call_count, 1)
            self.pipeline.predict_proba.assert_not_called()

    def test_missing_freeze_and_changed_freeze_fail(self):
        self.config_path.unlink()
        with self.assertRaises(FileNotFoundError):
            self.run_fake()
        self.config_path.write_text('{}')
        with self.assertRaises(RuntimeError):
            self.run_fake()

    def test_completed_state_mismatch_fails_without_access(self):
        (self.root/'reports/final_evaluation.json').write_text(json.dumps(
            {'status': 'complete', 'config_sha256': 'wrong'}
        ))
        with patch('src.final_evaluation._load_holdout') as loader:
            with self.assertRaisesRegex(RuntimeError, 'no retry'):
                self.run_fake()
            loader.assert_not_called()

    def test_invalid_partition_blocks_fit(self):
        self.x.index = np.arange(1, 321)
        with patch('src.final_evaluation.build_final_pipeline') as factory:
            with self.assertRaises(ValueError):
                self.run_fake()
            factory.assert_not_called()

    def test_invalid_probabilities_leave_started_state(self):
        self.pipeline.predict_proba.return_value = np.full((80, 2), np.nan)
        with patch('src.final_evaluation.build_final_pipeline', return_value=self.pipeline), \
                patch('src.final_evaluation._load_holdout', return_value=(self.hx, self.hy)):
            with self.assertRaises(ValueError):
                self.run_fake()
        state = json.loads((self.root/'reports/final_evaluation.json').read_text())
        self.assertEqual(state['status'], 'started')

    def test_prepare_freezes_and_validates_without_holdout(self):
        self.config_path.unlink()
        r = pd.DataFrame({'C': C_VALUES, 'f1': [1.]*4, 'recall': [1.]*4})
        with patch('src.final_evaluation.load_exploration_data', return_value=(self.x, self.y, self.boundary)), \
                patch('src.final_evaluation._provenance', return_value={'synthetic': True}), \
                patch('src.final_evaluation.search_development', return_value=r) as search, \
                patch('src.final_evaluation._load_holdout') as loader:
            config, *_ = prepare_configuration(self.root)
            self.assertEqual(config['selected_C'], 1)
            self.assertEqual(prepare_configuration(self.root)[0], config)
            self.assertEqual(search.call_count, 1)
            loader.assert_not_called()
            with patch('src.final_evaluation._provenance', return_value={'changed': True}):
                with self.assertRaises(RuntimeError):
                    prepare_configuration(self.root)
            report = self.root/'reports/optimization_results.csv'
            report.write_text(report.read_text()+'\n')
            with self.assertRaises(RuntimeError):
                prepare_configuration(self.root)

    def test_real_development_search_fold_isolation_and_reproducibility(self):
        x, y, boundary = load_exploration_data(ROOT)
        before_x, before_y = x.copy(deep=True), y.copy(deep=True)
        folds = build_folds(x, y)
        original = NormalizeFeatures.fit
        seen = []
        allowed = [tuple(x.iloc[t].index) for t, _ in folds]
        def audit(instance, tx, ty=None):
            self.assertIn(tuple(tx.index), allowed)
            self.assertTrue(set(tx.index).isdisjoint(boundary['holdout_indices']))
            self.assertEqual(tx.columns.tolist(), FEATURES)
            seen.append(tuple(tx.index))
            return original(instance, tx, ty)
        with patch.object(NormalizeFeatures, 'fit', audit), \
                patch('src.final_evaluation._load_holdout') as loader:
            first = search_development(x, y, folds)
            second = search_development(x, y, folds)
            loader.assert_not_called()
        self.assertEqual(seen, allowed*8)
        columns = [c for c in first if c not in ['fit_seconds', 'predict_seconds']]
        pd.testing.assert_frame_equal(first[columns], second[columns])
        self.assertEqual(len(first), 20)
        self.assertEqual(set(first.C), set(C_VALUES))
        pd.testing.assert_frame_equal(x, before_x)
        pd.testing.assert_series_equal(y, before_y)


if __name__ == '__main__':
    unittest.main()
