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
    n_inputs = len(columns)
    reference = background.to_numpy(dtype=float)
    values = reading.loc[columns].to_numpy(dtype=float)

    # Enumerate all coalitions. Missing inputs come from the same reference row.
    # The prediction function recalculates derived features for each hybrid row.
    coalitions = np.arange(1 << n_inputs)
    bits = 1 << np.arange(n_inputs)
    masks = (coalitions[:, None] & bits) != 0
    hybrids = np.where(masks[:, None, :], values, reference[None, :, :])
    frame = pd.DataFrame(hybrids.reshape(-1, n_inputs), columns=columns)
    means = predict(frame).reshape(len(coalitions), len(background)).mean(axis=1)

    sizes = masks.sum(axis=1)
    weights = np.array([1 / (n_inputs * comb(n_inputs - 1, k)) for k in range(n_inputs)])
    contributions = {}
    for index, feature in enumerate(columns):
        without = coalitions[~masks[:, index]]
        with_feature = without | bits[index]
        change = means[with_feature] - means[without]
        contributions[feature] = float(weights[sizes[without]] @ change)

    return {
        "reference_probability": float(means[0]),
        "probability": float(means[-1]),
        "reference_size": len(background),
        "values": reading.loc[columns].to_dict(),
        "contributions": contributions,
    }
