"""Exact SHAP values for the six original inputs to the calibrated predictor."""

from math import comb
from typing import Callable

import numpy as np
import pandas as pd


def sample_background(train: pd.DataFrame, config: dict, size: int) -> pd.DataFrame:
    """Sample original training inputs without labels, identifiers, or derived values."""
    names = config["data"]["feature_names"]
    columns = [names[column] for column in config["data"]["feature_columns"]]
    return train.loc[:, columns].sample(
        n=min(size, len(train)), random_state=config["project"]["random_seed"]
    ).reset_index(drop=True)


def exact_shap(
    reading: pd.Series,
    background: pd.DataFrame,
    predict: Callable[[pd.DataFrame], np.ndarray],
) -> dict:
    """Explain a probability as the reference mean plus signed SHAP contributions."""
    columns = list(background.columns)
    means, changes = _shapley_values(reading.to_frame().T, background, predict)
    return {
        "reference_probability": float(means[0, 0]),
        "probability": float(means[0, -1]),
        "reference_size": len(background),
        "values": reading.loc[columns].to_dict(),
        "contributions": dict(zip(columns, changes[0].tolist())),
    }


def shap_contributions(
    readings: pd.DataFrame,
    background: pd.DataFrame,
    predict: Callable[[pd.DataFrame], np.ndarray],
) -> pd.DataFrame:
    """Return signed SHAP values for a small set of original input readings."""
    _, changes = _shapley_values(readings, background, predict)
    return pd.DataFrame(changes, index=readings.index, columns=background.columns)


def _shapley_values(readings, background, predict):
    columns = list(background.columns)
    n_inputs = len(columns)
    reference = background.to_numpy(dtype=float)
    values = readings.loc[:, columns].to_numpy(dtype=float)

    # Enumerate all coalitions. Missing inputs come from the same reference row.
    # The prediction function recalculates derived features for each hybrid row.
    coalitions = np.arange(1 << n_inputs)
    bits = 1 << np.arange(n_inputs)
    masks = (coalitions[:, None] & bits) != 0
    hybrids = np.where(
        masks[None, :, None, :], values[:, None, None, :], reference[None, None, :, :]
    )
    # Many masks produce identical rows, especially across the training references.
    unique_rows, inverse = np.unique(hybrids.reshape(-1, n_inputs), axis=0, return_inverse=True)
    probabilities = predict(pd.DataFrame(unique_rows, columns=columns))[inverse]
    means = probabilities.reshape(len(readings), len(coalitions), len(background)).mean(axis=2)

    sizes = masks.sum(axis=1)
    weights = np.array([1 / (n_inputs * comb(n_inputs - 1, k)) for k in range(n_inputs)])
    contributions = np.empty((len(readings), n_inputs))
    for index in range(n_inputs):
        without = coalitions[~masks[:, index]]
        with_feature = without | bits[index]
        change = means[:, with_feature] - means[:, without]
        contributions[:, index] = change @ weights[sizes[without]]
    return means, contributions
