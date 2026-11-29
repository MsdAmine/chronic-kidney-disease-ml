"""Synthetic input/inference/UI tests; no real holdout evaluation."""

import copy
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.data import FEATURES, LEVELS, NUMERICAL, load_exploration_data
from src.inference import (
    CATEGORIES, build_input_frame, inference_fingerprint,
    load_inference_pipeline, predict_class,
)
from src.preprocessing import NormalizeFeatures

ROOT = Path(__file__).resolve().parents[1]


def synthetic_values():
    return {name: 1.0 if name in NUMERICAL else LEVELS[name][0]
            if name in LEVELS else next(iter(CATEGORIES[name]))
            for name in FEATURES}


class InferenceTests(unittest.TestCase):
    def test_schema_types_and_mapping(self):
        values = synthetic_values()
        values['ba'] = 'Not present'
        values['rbc'] = 'Abnormal'
        values['htn'] = 'No'
        before = copy.deepcopy(values)
        frame = build_input_frame(dict(reversed(list(values.items()))))
        self.assertEqual(frame.columns.tolist(), FEATURES)
        self.assertEqual(frame.shape, (1, 24))
        self.assertEqual(frame.at[0, 'ba'], 'notpresent')
        self.assertEqual(frame.at[0, 'rbc'], 'abnormal')
        self.assertEqual(frame.at[0, 'htn'], 'no')
        self.assertEqual(values, before)
        for name in FEATURES:
            self.assertEqual(frame[name].dtype,
                             float if name in NUMERICAL or name in LEVELS else object)
        for feature, mapping in CATEGORIES.items():
            for display, token in mapping.items():
                values[feature] = display
                self.assertEqual(build_input_frame(values).at[0, feature], token)

    def test_missing_and_entirely_missing(self):
        values = dict.fromkeys(FEATURES)
        with self.assertRaises(ValueError):
            build_input_frame(values)
        values['age'] = 20.5
        frame = build_input_frame(values)
        self.assertEqual(frame.isna().sum().sum(), 23)
        values['sc'] = np.nan
        self.assertTrue(build_input_frame(values)['sc'].isna().all())

    def test_invalid_values_and_schema(self):
        for feature, value in [('age', -1), ('age', True), ('age', '20'),
                               ('sc', np.inf), ('pot', -np.inf),
                               ('al', 1.5), ('sg', 1.1), ('ba', 'incorrect'),
                               ('htn', ['Yes'])]:
            values = synthetic_values()
            values[feature] = value
            with self.subTest(feature=feature, value=value), self.assertRaises(ValueError):
                build_input_frame(values)
        for values in [{}, dict(synthetic_values(), target=1)]:
            with self.assertRaises(ValueError):
                build_input_frame(values)

    def test_threshold_and_probability_class_order(self):
        pipeline = Mock()
        pipeline.classes_ = np.array([1, 0])
        frame = build_input_frame(synthetic_values())
        for score, expected in [(0.49, 'Not CKD'), (0.5, 'CKD'), (0.9, 'CKD')]:
            pipeline.predict_proba.return_value = np.array([[score, 1-score]])
            self.assertEqual(predict_class(pipeline, frame), expected)
        with self.assertRaises(ValueError):
            predict_class(pipeline, frame.assign(target=0))

    def test_development_only_fit_frozen_params_and_reproducibility(self):
        x, y, boundary = load_exploration_data(ROOT)
        original = NormalizeFeatures.fit
        seen = []
        def audit(instance, tx, ty=None):
            pd.testing.assert_frame_equal(tx, x)
            pd.testing.assert_series_equal(ty, y)
            self.assertTrue(set(tx.index).isdisjoint(boundary['holdout_indices']))
            seen.append(tuple(tx.index))
            return original(instance, tx, ty)
        with patch.object(NormalizeFeatures, 'fit', audit), \
                patch('src.final_evaluation._load_holdout', side_effect=AssertionError), \
                patch('src.final_evaluation.evaluate_once', side_effect=AssertionError), \
                patch('src.final_evaluation.search_development', side_effect=AssertionError):
            first, second = load_inference_pipeline(ROOT), load_inference_pipeline(ROOT)
        self.assertEqual(len(seen), 2)
        config = json.loads((ROOT/'reports/final_model_config.json').read_text())
        self.assertEqual(first['classifier'].get_params(), config['classifier'])
        frame = build_input_frame(synthetic_values())
        before = frame.copy(deep=True)
        coef = first['classifier'].coef_.copy()
        self.assertEqual(predict_class(first, frame), predict_class(second, frame))
        np.testing.assert_array_equal(first.predict_proba(frame), second.predict_proba(frame))
        np.testing.assert_array_equal(first['classifier'].coef_, coef)
        pd.testing.assert_frame_equal(frame, before)

    def test_missing_files_and_version_mismatch(self):
        with self.assertRaises(FileNotFoundError):
            load_inference_pipeline(ROOT/'missing-project')
        with patch('src.inference.version', return_value='incompatible'):
            with self.assertRaisesRegex(ValueError, 'versions'):
                load_inference_pipeline(ROOT)
        self.assertEqual(inference_fingerprint(ROOT), inference_fingerprint(ROOT))


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)

    def test_progressive_form_layout(self):
        app = AppTest.from_file(str(ROOT/'streamlit_app.py')).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.expander), 1)
        extra = app.expander[0]
        self.assertEqual(extra.label, 'Additional clinical measurements (20)')
        self.assertFalse(extra.proto.expanded)
        main = {'age', 'bp', 'hemo', 'sc'}
        widgets = list(app.number_input) + list(app.selectbox)
        extra_widgets = list(extra.number_input) + list(extra.selectbox)
        self.assertEqual({w.key for w in widgets}, set(FEATURES))
        self.assertEqual(len(widgets), 24)
        self.assertEqual(len(extra_widgets), 20)
        self.assertEqual({w.key for w in extra_widgets}, set(FEATURES) - main)
        self.assertEqual(app.button(key='predict').proto.type, 'primary')
        self.assertTrue(all(w.value is None for w in widgets))

    def test_completeness_counting_and_live_updates(self):
        from streamlit_app import count_measurements
        values = dict.fromkeys(FEATURES)
        self.assertEqual(count_measurements(values), 0)
        values.update(age=0.0, al=0, ba='Not present', htn='No', sc=np.nan)
        self.assertEqual(count_measurements(values), 4)
        self.assertEqual(count_measurements(synthetic_values()), 24)
        with patch('src.inference.load_inference_pipeline') as loader:
            app = AppTest.from_file(str(ROOT/'streamlit_app.py')).run()
            self.assertIn('Measurements provided: 0 / 24',
                          [m.value for m in app.markdown])
            self.assertEqual(app.get('progress')[0].proto.value, 0)
            app.number_input(key='age').set_value(0.0).run()
            self.assertIn('Measurements provided: 1 / 24',
                          [m.value for m in app.markdown])
            app.selectbox(key='ba').select('Not present').run()
            self.assertIn('Measurements provided: 2 / 24',
                          [m.value for m in app.markdown])
            self.assertGreater(app.get('progress')[0].proto.value, 0)
            self.assertIn('not been separately validated', app.info[0].value)
            for name, value in synthetic_values().items():
                widget = (app.number_input if name in NUMERICAL
                          else app.selectbox)(key=name)
                widget.set_value(value)
            app.run()
            self.assertIn('Measurements provided: 24 / 24',
                          [m.value for m in app.markdown])
            self.assertEqual(app.get('progress')[0].proto.value, 100)
            self.assertFalse(app.info)
            app.button(key='reset').click().run()
            self.assertIn('Measurements provided: 0 / 24',
                          [m.value for m in app.markdown])
            self.assertEqual(app.get('progress')[0].proto.value, 0)
            loader.assert_not_called()

    def test_form_prediction_cache_and_reset(self):
        original = load_inference_pipeline
        with patch('src.inference.load_inference_pipeline', wraps=original) as loader:
            app = AppTest.from_file(str(ROOT/'streamlit_app.py')).run(timeout=30)
            self.assertFalse(app.exception)
            self.assertEqual(len(app.number_input), 11)
            self.assertEqual(len(app.selectbox), 13)
            app.button(key='predict').click().run()
            self.assertTrue(app.error)
            loader.assert_not_called()
            app.number_input(key='age').set_value(40.0)
            app.button(key='predict').click().run(timeout=30)
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertTrue(app.metric)
            self.assertEqual(app.metric[0].label, 'Educational model prediction')
            self.assertIn(app.metric[0].value, ['CKD', 'Not CKD'])
            self.assertIn(app.session_state['prediction'], ['CKD', 'Not CKD'])
            app.number_input(key='age').set_value(41.0)
            app.number_input(key='bgr').set_value(100.0)
            app.selectbox(key='ba').select('Not present')
            app.button(key='predict').click().run(timeout=30)
            self.assertEqual(loader.call_count, 1)
            app.number_input(key='age').set_value(42.).run()
            self.assertFalse(app.metric)
            self.assertEqual(loader.call_count, 1)
            app.button(key='reset').click().run()
            self.assertTrue(all(w.value is None for w in app.number_input))
            self.assertFalse(app.metric)
            self.assertTrue(all(w.value is None for w in app.selectbox))

    def test_unavailable_model_and_educational_label(self):
        with patch('src.inference.load_inference_pipeline', side_effect=ValueError):
            app = AppTest.from_file(str(ROOT/'streamlit_app.py')).run()
            self.assertIn('Educational use only', app.warning[0].value)
            app.number_input(key='age').set_value(25.)
            app.button(key='predict').click().run(timeout=30)
            self.assertFalse(app.exception)
            self.assertIn('Model unavailable', app.error[0].value)
            self.assertFalse(app.metric)


if __name__ == '__main__':
    unittest.main()
