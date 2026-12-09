"""Load and run the trained predictor without importing Streamlit."""

import pandas as pd

from src.inference.batch import default_mapping_for_raw_dataset, score_frame
from src.models.trainer import load_model_artifacts
from src.preprocessing.pipeline import preprocess_single_input


def load_predictor(config, project_root):
    artifacts = load_model_artifacts(config, project_root)
    return artifacts, artifacts["config"]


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


def predict_reading(reading, artifacts, config):
    """Estimate the failure probability for one reading."""
    validate_readings(pd.DataFrame([reading]), config)
    features = preprocess_single_input(
        reading, config, artifacts["scaler"], artifacts["feature_stats"],
        artifacts["feature_names"], artifacts["numerical_cols"],
    )
    return float(artifacts["best_model_calibrated"].predict_proba(features)[0, 1])


def predict_csv(frame, artifacts, config):
    """Validate a telemetry table and append model scores."""
    mapping = validate_readings(frame, config)
    validated = frame.copy()
    type_column = mapping["type"]
    encoding = config["preprocessing"]["type_encoding"]
    codes = validated[type_column].astype("string").str.strip().str.upper().map(encoding)
    validated[type_column] = codes.fillna(pd.to_numeric(validated[type_column], errors="coerce"))
    scored = score_frame(
        validated, mapping, artifacts["best_model_calibrated"], artifacts["scaler"], config,
        artifacts["feature_stats"], artifacts["feature_names"], artifacts["numerical_cols"],
    )
    return frame.assign(**scored)
