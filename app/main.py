"""Streamlit entry point for machine failure prediction."""

from itertools import batched
import logging
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.batch import render_batch
from app.explanation import render_explanation
from src.data.loader import load_config
from src.inference.service import explain_reading, load_predictor, predict_reading
from src.models.trainer import artifact_path
from src.risk.scoring import compute_risk_score, get_risk_category

logger = logging.getLogger(__name__)
TRAIN_COMMAND = "python scripts/train_pipeline.py --mode baseline"


@st.cache_resource(max_entries=1, show_spinner=False)
def get_predictor(model_version):
    """Reload the model when training replaces the bundle."""
    return load_predictor(load_config(), PROJECT_ROOT)


def render_setup(config):
    st.info("Train a model on the bundled AI4I dataset to start scoring readings.")
    if st.button("Train model", type="primary"):
        from src.models.baseline import train_baseline

        try:
            with st.spinner("Training and evaluating the model..."):
                train_baseline(config, PROJECT_ROOT, generate_plots=False)
        except (FileNotFoundError, ValueError) as exc:
            st.error(str(exc))
        except Exception:
            logger.exception("Training failed")
            st.error("Training failed. Run the terminal command to see the details.")
        else:
            st.rerun()
    st.code(TRAIN_COMMAND, language="bash")


def render_reading(artifacts, config, model_version):
    with st.form("reading"):
        st.subheader("Sensor readings")
        st.caption("Example values are prefilled.")
        sensors = config["sensor_inputs"]
        encoding = config["preprocessing"]["type_encoding"]
        grades = list(encoding)
        reading = {}
        for row in batched([*sensors, "type"], 2):
            for field, column in zip(row, st.columns(len(row))):
                if field == "type":
                    grade = column.selectbox("Product type", grades, index=grades.index("M"))
                    reading[field] = encoding[grade]
                else:
                    settings = sensors[field]
                    reading[field] = column.number_input(
                        settings["label"], min_value=settings["min"], max_value=settings["max"],
                        value=settings["default"], step=settings["step"], key=field,
                    )
        submitted = st.form_submit_button("Estimate failure risk", type="primary")

    if submitted:
        st.session_state.pop("assessment", None)
        try:
            probability = predict_reading(reading, artifacts, config)
        except ValueError as exc:
            st.error(str(exc))
            return
        except Exception:
            logger.exception("Prediction failed")
            st.error("The model could not score this reading. Check the training setup and try again.")
            return

        explanation = None
        try:
            with st.spinner("Calculating SHAP contributions..."):
                explanation = explain_reading(pd.DataFrame([reading]), artifacts, config)
        except (ValueError, KeyError):
            logger.exception("Could not explain the prediction")

        st.session_state["assessment"] = (model_version, probability, explanation)

    assessment = st.session_state.get("assessment")
    if assessment is None or assessment[0] != model_version:
        return

    _, probability, explanation = assessment
    score = compute_risk_score(probability, config)
    band = get_risk_category(score, config)["label"].title()
    threshold = config["prediction"]["probability_threshold"]
    st.subheader("Assessment")
    left, right = st.columns(2)
    left.metric("Failure probability", f"{probability:.2%}")
    right.metric("Risk score", f"{score:.1f} / 100")
    status = "Flagged for review" if probability >= threshold else "Below the alert threshold"
    st.caption(f"{band} · {status} at the {threshold:.0%} decision threshold.")
    if explanation is not None:
        render_explanation(explanation, config)
    else:
        st.warning("SHAP contributions are unavailable for this model bundle. Retrain the model to restore them.")


def render_metrics(metrics):
    result = metrics["test"]
    with st.expander("Model performance"):
        st.write(f"{result['model']} with {metrics['calibration']} calibration")
        st.caption(
            f"Held-out AI4I test set · {metrics['split_rows']['test']:,} readings · "
            f"{metrics['test_failures']} recorded failures"
        )
        st.dataframe({
            "Metric": ["Precision", "Recall", "F1", "Average precision"],
            "Score": [f"{result[key]:.3f}" for key in ("precision", "recall", "f1", "pr_auc")],
        }, hide_index=True)


def main():
    st.set_page_config(page_title="Machine failure prediction", layout="centered")
    st.title("Machine failure prediction")
    st.write("Estimate failure risk from manufacturing sensor readings.")
    st.caption("Model trained on the synthetic AI4I 2020 benchmark.")

    config = load_config()
    model_path = artifact_path(config, PROJECT_ROOT)
    try:
        version = model_path.stat().st_mtime_ns
    except FileNotFoundError:
        render_setup(config)
        return

    try:
        artifacts, config = get_predictor(version)
    except Exception:
        logger.exception("Could not load the model")
        st.error("The trained model could not be loaded. Recreate it with the command below.")
        st.code(TRAIN_COMMAND, language="bash")
        return

    render_reading(artifacts, config, version)
    render_batch(artifacts, config, version)
    render_metrics(artifacts["metrics"])


if __name__ == "__main__":
    main()
