"""Smoke tests for the Streamlit prediction flow."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.data.loader import load_config, load_training_dataset
from src.inference.service import explain_reading, load_predictor, predict_csv, predict_reading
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
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    assert not app.exception
    assert app.button[0].label == "Train model"


def test_dashboard_estimates_a_reading(predictor):
    app = AppTest.from_file(str(APP), default_timeout=90).run()
    assert not app.exception
    assert not app.error
    app.number_input(key="tool_wear_min").set_value(220)
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    metrics = {metric.label: metric.value for metric in app.metric}
    assert app.title[0].value == "Equipment dashboard"
    assert app.metric[0].label == "Failure probability"
    assert any(heading.value == "SHAP feature importance" for heading in app.subheader)
    assert app.radio(key="equipment_split").value == "Held-out test"
    test_metrics = predictor[0]["metrics"]["test"]
    (_, false_positives), (false_negatives, true_positives) = test_metrics["confusion_matrix"]
    assert int(metrics["Recorded failures"]) == true_positives + false_negatives
    assert int(metrics["Model alerts"]) == true_positives + false_positives
    assert int(metrics["Missed failures"]) == false_negatives
    equipment_table = next(table.value for table in app.dataframe if "Recorded condition" in table.value)
    assert equipment_table["Recorded condition"].eq("Failed").all()
    probability = metrics["Failure probability"]
    assert 0 <= float(probability.rstrip("%")) <= 100
    assert any(heading.value == "Why this prediction?" for heading in app.subheader)
    charts = app.get("arrow_vega_lite_chart")
    assert len(charts) == 4
    assert any(heading.value == "Precision–recall curve" for heading in app.subheader)
    assert any("Average precision: " in block.value for block in app.caption)
    app.radio(key="equipment_split").set_value("Training").run()
    assert not app.exception
    assert app.radio(key="equipment_split").value == "Training"
    assert any("7,000 equipment readings" in block.value for block in app.markdown)
    assert next(metric.value for metric in app.metric if metric.label == "Failure probability") == probability
    assert any(heading.value == "Why this prediction?" for heading in app.subheader)

    edit = next(button for button in app.button if button.label == "Edit sensor readings")
    edit.click().run()
    assert app.number_input(key="tool_wear_min").value == 220

    raw, _ = load_training_dataset(predictor[1], PROJECT_ROOT)
    flagged = raw.loc[raw["UDI"].eq(4259)].iloc[0].rename(predictor[1]["data"]["feature_names"])
    reading = {field: flagged[field] for field in predictor[1]["sensor_inputs"]}
    for field, value in reading.items():
        app.number_input(key=field).set_value(value)
    reading["type"] = predictor[1]["preprocessing"]["type_encoding"][flagged["type"]]
    expected = predict_reading(reading, *predictor)
    next(button for button in app.button if button.label == "Estimate failure risk").click().run()
    assert not app.exception
    assert app.metric[0].value == f"{expected:.2%}"
    assert app.metric[0].value != probability
    assert any(block.value.startswith(f"Previous reading: {probability}") for block in app.caption)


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


def test_shap_values_explain_the_calibrated_prediction(predictor):
    artifacts, config = predictor
    raw, _ = load_training_dataset(config, PROJECT_ROOT)
    row = raw.loc[raw["UDI"].eq(4259)]
    explanation = explain_reading(row, artifacts, config)
    probability = predict_csv(row, artifacts, config)["failure_probability"].iloc[0]
    contributions = explanation["contributions"]

    assert set(contributions) == {*config["sensor_inputs"], "type"}
    assert explanation["probability"] == pytest.approx(probability)
    assert explanation["reference_probability"] + sum(contributions.values()) == pytest.approx(probability)
    assert any(value > 0 for value in contributions.values())

    background = artifacts["shap_background"].copy()
    grade_map = {code: grade for grade, code in config["preprocessing"]["type_encoding"].items()}
    background["type"] = background["type"].map(grade_map)
    reference = predict_csv(background, artifacts, config)["failure_probability"].mean()
    assert explanation["reference_probability"] == pytest.approx(reference)
