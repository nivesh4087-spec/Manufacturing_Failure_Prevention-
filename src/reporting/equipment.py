"""Predictions and SHAP summaries for the model's recorded dataset splits."""

import numpy as np
import pandas as pd

from src.inference.service import explain_readings, load_model_dataset, predict_csv
from src.preprocessing.pipeline import split_data


def score_equipment_split(split, artifacts, config, project_root):
    """Score the original train or held-out test records with their known labels."""
    raw = load_model_dataset(artifacts, config, project_root)
    target = config["data"]["target_column"]
    train, _, test, *_ = split_data(raw, config, target_col=target)
    selected = {"train": train, "test": test}[split]
    scored = predict_csv(raw.loc[selected.index], artifacts, config)
    failure = scored[target].eq(1)
    flagged = scored["prediction"].eq("FAILURE")
    return scored.assign(
        recorded_failure=failure,
        review_status=np.select(
            [failure & flagged, failure, flagged],
            ["Failure flagged", "Missed failure", "False alarm"],
            default="Normal",
        ),
    )


def split_shap_importance(scored, artifacts, config, sample_size):
    """Compare mean absolute SHAP in samples of failed and normal equipment."""
    samples = [
        group.sample(n=min(sample_size, len(group)), random_state=config["project"]["random_seed"])
        for _, group in scored.groupby("recorded_failure")
    ]
    sample = pd.concat(samples)
    contributions = explain_readings(sample, artifacts, config).abs() * 100
    summary = contributions.groupby(sample["recorded_failure"]).mean()
    counts = sample["recorded_failure"].value_counts().to_dict()
    return summary, counts
