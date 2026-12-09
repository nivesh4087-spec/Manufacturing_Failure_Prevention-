import pandas as pd
import pytest

from src.explainability.local import exact_shap


def test_exact_shap_splits_an_interaction_and_ignores_unused_inputs():
    reference = pd.DataFrame({"a": [0, 0], "b": [0, 0], "unused": [0, 1]})
    reading = pd.Series({"a": 1, "b": 1, "unused": 2})

    def predict(rows):
        return (0.2 + 0.6 * rows["a"] * rows["b"]).to_numpy()

    explanation = exact_shap(reading, reference, predict)
    assert explanation["reference_probability"] == pytest.approx(0.2)
    assert explanation["probability"] == pytest.approx(0.8)
    assert explanation["contributions"] == pytest.approx({"a": 0.3, "b": 0.3, "unused": 0})
