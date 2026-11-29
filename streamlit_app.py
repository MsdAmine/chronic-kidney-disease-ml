"""Local educational CKD demonstration; inputs are never persisted."""

from pathlib import Path

import pandas as pd
import streamlit as st

from src.data import FEATURES, LEVELS, NUMERICAL
from src.inference import (
    CATEGORIES, LABELS, build_input_frame, inference_fingerprint,
    load_inference_pipeline, predict_class,
)

ROOT = Path(__file__).resolve().parent


@st.cache_resource(show_spinner='Preparing the educational model...')
def cached_pipeline(root, fingerprint):
    """Cache only the fitted read-only model, never entered data/predictions."""
    return load_inference_pipeline(Path(root))


def reset_form():
    for feature in FEATURES:
        st.session_state[feature] = None
    st.session_state.pop('prediction', None)


def clear_prediction():
    st.session_state.pop('prediction', None)


def count_measurements(values):
    """Count provided source features; zero and negative-category answers count."""
    return sum(not pd.isna(values.get(feature)) for feature in FEATURES)


def render_fields(features):
    """Render source-compatible controls in two columns."""
    values = {}
    columns = st.columns(2)
    for i, feature in enumerate(features):
        with columns[i % 2]:
            if feature in NUMERICAL:
                help_text = (
                    'UCI specifies gms without a concentration denominator.'
                    if feature == 'hemo' else
                    'UCI provides no unit for this field.'
                    if feature == 'pcv' else None
                )
                values[feature] = st.number_input(
                    LABELS[feature], min_value=0.0, value=None,
                    key=feature, help=help_text, on_change=clear_prediction,
                    placeholder='Unknown / not measured',
                )
            else:
                options = (LEVELS[feature] if feature in LEVELS
                           else list(CATEGORIES[feature]))
                values[feature] = st.selectbox(
                    LABELS[feature], options, index=None, key=feature,
                    on_change=clear_prediction,
                    placeholder='Unknown / not measured',
                )
    return values


def main():
    st.set_page_config(page_title='CKD educational demonstration', layout='wide')
    st.title('CKD prediction demo')
    st.write('Explore an educational classification model using synthetic '
             'clinical measurements.')
    st.warning('Educational use only. Not a medical diagnosis or a clinically '
               'validated assessment.')
    st.caption('Optional fields may be left unknown. Predictions based on '
               'incomplete measurements may be less reliable; the model has '
               'not been validated for arbitrary missing-input patterns.')
    # Independent widgets rerun on edits so completeness updates before prediction.
    with st.container(border=True):
        main_features = ['age', 'bp', 'hemo', 'sc']
        values = render_fields(main_features)
        with st.expander('Additional clinical measurements (20)', expanded=False):
            groups = [
                ('Other numerical measurements',
                 [f for f in NUMERICAL if f not in main_features]),
                ('Recorded grades and specific gravity', list(LEVELS)),
                ('Clinical categories', list(CATEGORIES)),
            ]
            for heading, features in groups:
                st.subheader(heading)
                values.update(render_fields(features))
        provided = count_measurements(values)
        st.write(f'Measurements provided: {provided} / 24')
        st.progress(provided / len(FEATURES))
        st.caption('Completeness describes inputs only; more measurements do '
                   'not guarantee an accurate prediction.')
        # A presentation threshold only, not a validated minimum for prediction.
        if provided < 12:
            st.info('Most measurements are missing. Predictions using incomplete '
                    'inputs have not been separately validated.')
        st.caption('Enter at least one field. Missing values use the frozen '
                   'preprocessing. No clinical reference ranges are enforced.')
        actions = st.columns([2, 1])
        with actions[0]:
            submitted = st.button(
                'Predict class', type='primary', key='predict', width='stretch'
            )
        with actions[1]:
            st.button(
                'Reset inputs', on_click=reset_form, key='reset', width='stretch'
            )
    if submitted:
        st.session_state.pop('prediction', None)
        try:
            frame = build_input_frame(values)
        except ValueError as error:
            st.error(str(error))
        else:
            try:
                pipeline = cached_pipeline(str(ROOT), inference_fingerprint(ROOT))
                st.session_state['prediction'] = predict_class(pipeline, frame)
            except (OSError, ValueError, KeyError, RuntimeError):
                st.error('Model unavailable. Check the local dataset, frozen files '
                         'and documented Python/package versions. No fallback is used.')
    if 'prediction' in st.session_state:
        st.metric('Educational model prediction', st.session_state['prediction'])
        st.caption('Not a medical diagnosis.')
    st.caption('Inputs remain in temporary session memory; they are not saved, '
               'logged or exported. Feature labels and units: UCI dataset 336.')


if __name__ == '__main__':
    main()
