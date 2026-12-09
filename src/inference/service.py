"""Load and run the trained predictor without importing Streamlit."""

from src.models.trainer import load_model_artifacts
from src.preprocessing.pipeline import preprocess_single_input


def load_predictor(config, project_root):
    artifacts = load_model_artifacts(config, project_root)
    return artifacts, artifacts["config"]


def predict_reading(reading, artifacts, config):
    """Return the failure probability and model-ready features for one reading."""
    features = preprocess_single_input(
        reading, config, artifacts["scaler"], artifacts["feature_stats"],
        artifacts["feature_names"], artifacts["numerical_cols"],
    )
    model = artifacts["best_model_calibrated"]
    return float(model.predict_proba(features)[0, 1]), features
