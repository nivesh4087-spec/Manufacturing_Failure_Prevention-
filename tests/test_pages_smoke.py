"""Smoke tests for the Streamlit prediction flow."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.data.loader import load_config, load_training_dataset
from src.inference.service import load_predictor, predict_csv, predict_reading
from src.models.trainer import artifact_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP = PROJECT_ROOT / "app" / "main.py"


@pytest.fixture(scope="module")
def predictor():
    config = load_config()
    if not artifact_path(config, PROJECT_ROOT).is_file():
        pytest.skip("Run the baseline training command before running the model smoke tests.")
    return load_predictor(config, PROJECT_ROOT)


def test_untrained_app_offers_training(monkeypatch):
    import src.models.trainer

    monkeypatch.setattr(
        src.models.trainer, "artifact_path", lambda config, root: root / "missing-model.joblib"
    )
    app = AppTest.from_file(str(APP)).run()
    assert not app.exception
    assert app.button[0].label == "Train model"


def test_dashboard_estimates_a_reading(predictor):
    app = AppTest.from_file(str(APP), default_timeout=45).run()
    assert not app.exception
    assert not app.error
    app.number_input(key="tool_wear_min").set_value(220)
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    assert app.metric[0].label == "Failure probability"
    probability = app.metric[0].value
    assert 0 <= float(probability.rstrip("%")) <= 100
    app.run()
    assert app.metric[0].value == probability


def test_csv_and_single_prediction_agree(predictor):
    artifacts, config = predictor
    raw, _ = load_training_dataset(config, PROJECT_ROOT)
    sample = raw.iloc[:3]
    predictions = predict_csv(sample, artifacts, config)
    assert predictions["failure_probability"].between(0, 1).all()

    reading = sample.iloc[0].rename(config["data"]["feature_names"]).to_dict()
    reading = {key: reading[key] for key in (*config["sensor_inputs"], "type")}
    reading["type"] = config["preprocessing"]["type_encoding"][reading["type"]]
    assert predictions["failure_probability"].iloc[0] == pytest.approx(
        predict_reading(reading, artifacts, config)
    )


def test_csv_rejects_unusable_readings(predictor):
    artifacts, config = predictor
    raw, _ = load_training_dataset(config, PROJECT_ROOT)
    invalid = raw.iloc[:1].assign(**{"Torque [Nm]": "unknown"})
    with pytest.raises(ValueError, match="Reading 1.*Torque"):
        predict_csv(invalid, artifacts, config)
