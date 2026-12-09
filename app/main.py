"""Streamlit entry point for machine failure prediction."""

import logging
from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.batch import render_batch
from src.data.loader import load_config
from src.inference.service import load_predictor, predict_reading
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


def render_reading(artifacts, config):
    with st.form("reading"):
        st.subheader("Sensor readings")
        st.caption("The form starts with an example. Replace it with your machine readings.")
        columns = st.columns(2)
        reading = {}
        for index, (field, settings) in enumerate(config["sensor_inputs"].items()):
            reading[field] = columns[index % 2].number_input(
                settings["label"], min_value=settings["min"], max_value=settings["max"],
                value=settings["default"], step=settings["step"], key=field,
            )
        encoding = config["preprocessing"]["type_encoding"]
        tag = columns[1].selectbox("Product type", list(encoding), index=list(encoding).index("M"))
        reading["type"] = encoding[tag]
        submitted = st.form_submit_button("Estimate failure risk", type="primary")

    if submitted:
        try:
            probability = predict_reading(reading, artifacts, config)
        except ValueError as exc:
            st.error(str(exc))
            return
        except Exception:
            logger.exception("Prediction failed")
            st.error("The model could not score this reading. Check the training setup and try again.")
            return

        score = compute_risk_score(probability, config)
        band = get_risk_category(score, config)["label"].title()
        threshold = config["prediction"]["probability_threshold"]
        st.subheader("Assessment")
        left, right = st.columns(2)
        left.metric("Failure probability", f"{probability:.1%}")
        right.metric("Risk score", f"{score:.1f} / 100")
        status = "Flagged for review" if probability >= threshold else "Below the alert threshold"
        st.caption(f"{band} · {status} at the {threshold:.0%} decision threshold.")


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

    render_reading(artifacts, config)
    render_batch(artifacts, config)
    render_metrics(artifacts["metrics"])


if __name__ == "__main__":
    main()
