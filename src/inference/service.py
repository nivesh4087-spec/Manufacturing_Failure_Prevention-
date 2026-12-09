"""Load, score, and explain readings with the trained predictor."""

from hashlib import sha256
import logging

import pandas as pd

from src.data.loader import load_training_dataset
from src.explainability.local import exact_shap, sample_background, shap_contributions
from src.inference.batch import default_mapping_for_raw_dataset, predict_probabilities, score_frame
from src.models.trainer import load_model_artifacts
from src.preprocessing.pipeline import encode_type_column, rename_columns, split_data

logger = logging.getLogger(__name__)


def load_predictor(config, project_root):
    artifacts = load_model_artifacts(config, project_root)
    trained_config = artifacts["config"]
    if "shap_background" not in artifacts:
        try:
            raw = load_model_dataset(artifacts, trained_config, project_root)
            encoded = encode_type_column(rename_columns(raw, trained_config), trained_config)
            train, *_ = split_data(encoded, trained_config)
            artifacts["shap_background"] = sample_background(
                train, trained_config, config["shap"]["local_background_samples"]
            )
        except (KeyError, OSError, ValueError):
            logger.warning("Could not restore the SHAP reference for the existing model bundle.")
    return artifacts, trained_config


def load_model_dataset(artifacts, config, project_root):
    """Load the dataset that matches the calibrated model's recorded fingerprint."""
    raw, path = load_training_dataset(config, project_root)
    if sha256(path.read_bytes()).hexdigest() != artifacts["metrics"].get("dataset_sha256"):
        raise ValueError("The dataset has changed since this model was trained. Retrain to review its readings.")
    return raw


def validate_readings(frame, config):
    """Resolve CSV columns and report the first bad reading with its data row."""
    if frame.empty:
        raise ValueError("The file must contain at least one reading.")

    mapping = default_mapping_for_raw_dataset(frame, config)
    for field, bounds in config["sensor_inputs"].items():
        if field not in mapping:
            raise ValueError(f"Missing reading for {bounds['label']}.")
        values = pd.to_numeric(frame[mapping[field]], errors="coerce")
        invalid = ~values.between(bounds["min"], bounds["max"])
        if invalid.any():
            row = invalid.to_numpy().nonzero()[0][0] + 1
            raise ValueError(
                f"Reading {row}: {bounds['label']} must be between {bounds['min']} and {bounds['max']}."
            )

    if "type" not in mapping:
        raise ValueError("Missing product type. Use L, M, or H.")
    encoding = config["preprocessing"]["type_encoding"]
    type_values = frame[mapping["type"]]
    valid_types = type_values.astype("string").str.strip().str.upper().isin(encoding)
    valid_types |= pd.to_numeric(type_values, errors="coerce").isin(encoding.values())
    if not valid_types.all():
        row = (~valid_types).to_numpy().nonzero()[0][0] + 1
        raise ValueError(f"Reading {row}: product type must be L, M, or H.")
    return mapping


def prepare_readings(frame, config):
    """Validate input and normalize column names and product types."""
    mapping = validate_readings(frame, config)
    validated = frame.loc[:, list(mapping.values())].rename(
        columns={source: field for field, source in mapping.items()}
    )
    encoding = config["preprocessing"]["type_encoding"]
    types = validated["type"]
    codes = types.astype("string").str.strip().str.upper().map(encoding)
    validated["type"] = codes.fillna(pd.to_numeric(types, errors="coerce"))
    return validated


def _predict(frame, artifacts, config):
    return predict_probabilities(
        frame, {column: column for column in frame}, artifacts["best_model_calibrated"],
        artifacts["scaler"], config, artifacts["feature_stats"], artifacts["feature_names"],
        artifacts["numerical_cols"],
    )


def predict_reading(reading, artifacts, config):
    """Estimate the failure probability for one reading."""
    validated = prepare_readings(pd.DataFrame([reading]), config)
    return float(_predict(validated, artifacts, config)[0])


def explain_reading(frame, artifacts, config):
    """Give SHAP contributions for one manual input or one uploaded row."""
    if len(frame) != 1:
        raise ValueError("Select one reading to explain.")
    reading = prepare_readings(frame, config).iloc[0]
    return exact_shap(reading, _background(artifacts), lambda rows: _predict(rows, artifacts, config))


def explain_readings(frame, artifacts, config):
    """Return one row of signed SHAP contributions per sampled input reading."""
    readings = prepare_readings(frame, config)
    return shap_contributions(
        readings, _background(artifacts), lambda rows: _predict(rows, artifacts, config)
    )


def _background(artifacts):
    background = artifacts.get("shap_background")
    if background is None or background.empty:
        raise ValueError("Train the model again to add the SHAP reference data.")
    return background


def predict_csv(frame, artifacts, config):
    """Validate a telemetry table and append model scores."""
    validated = prepare_readings(frame, config)
    scored = score_frame(
        validated, {column: column for column in validated}, artifacts["best_model_calibrated"],
        artifacts["scaler"], config,
        artifacts["feature_stats"], artifacts["feature_names"], artifacts["numerical_cols"],
    )
    return frame.assign(**scored)
