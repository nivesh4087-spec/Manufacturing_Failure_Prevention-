# System pipeline and feature guide

The prototype estimates machine-failure risk for a single equipment reading. It uses the public AI4I 2020 dataset to demonstrate the workflow proposed in the ceiling-fan challenge. A production failure forecast for Novella needs site-specific labels and a defined warning window.

## From training data to dashboard

```mermaid
flowchart TD
    A["AI4I CSV"] --> B["Validate schema, readings, and labels"]
    B --> C["Split training, validation, and test data"]
    C --> D["Fit feature transformations on training data"]
    D --> E["Fit class-weighted classifiers"]
    E --> F["Select the winner on validation F1"]
    F --> G["Calibrate probabilities on training folds"]
    G --> H["Evaluate on held-out test data"]
    G --> I["Save model and fitted preprocessing"]
    J["Manual reading or CSV upload"] --> K["Validate inputs"]
    K --> L["Apply saved preprocessing and predict"]
    I --> L
    L --> M["Show equipment statuses and SHAP for the selected split and reading"]
```

1. **Validate the data.** The CSV contains 10,000 synthetic readings, including 339 labelled failures. The repository checks the required columns, missing values, and records with repeated readings. The model uses the published `Machine failure` label. It excludes record identifiers and the five failure-mode columns, which contain information about the outcome. The published label differs from the union of those flags on 27 rows. [UCI dataset](https://archive.ics.uci.edu/dataset/601/ai4i%2B2020%2Bpredictive%2Bmaintenance%2Bdataset)
2. **Hold out validation and test data.** A stratified split with seed 42 gives 7,000 training, 1,500 validation, and 1,500 test readings. Stratification preserves a similar failure proportion across the splits.
3. **Build the model inputs.** Encode product type, calculate ten derived features, and standardize numeric inputs. Fit the scaler and percentile cutoffs on training data. Reuse them in validation, testing, and the app.
4. **Fit and select a classifier.** The baseline compares class-weighted Random Forest and HistGradientBoosting. Class weights give rare failures more influence during fitting. Random Forest won with a validation F1 of 0.8211 against 0.7917. Average precision breaks an F1 tie.
5. **Calibrate and test.** Isotonic calibration uses training folds to adjust the model's probability estimates. The calibrated classifier is evaluated on the held-out set. The app loads the saved model and its matching preprocessing and metrics from `models/model.joblib`.

[Training pipeline](../scripts/train_pipeline.py) · [Preprocessing](../src/preprocessing/pipeline.py) · [Training and evaluation](../src/models/training.py)

## The six original inputs

| Input | What it measures | Why it is useful |
| --- | --- | --- |
| Product type `type` | AI4I product-quality variant, encoded as L = 0, M = 1, H = 2. | Different product variants can place different demands on tooling and equipment. A Novella pilot would agree on a local product or process identifier. |
| Air temperature `air_temp_k` | Ambient temperature in kelvin. | Provides context for the process temperature and the available thermal gradient. |
| Process temperature `process_temp_k` | Temperature of the monitored process in kelvin. | Helps characterize sustained heat and operating conditions. |
| Rotational speed `rotational_speed_rpm` | Revolutions per minute. | Helps identify operating regimes and makes it possible to estimate mechanical power from torque. |
| Torque `torque_nm` | Twisting moment in newton-metres. | Represents the load on rotating equipment and helps identify heavy loading. |
| Tool wear `tool_wear_min` | Accumulated tool-use minutes in AI4I. | Provides a measure of accumulated use. A pilot would define the relevant service, reset, or replacement event for its station. |

## The ten derived inputs

These values are calculated from the six original inputs. The presenter only enters the original readings.

| Feature | Calculation | Meaning |
| --- | --- | --- |
| Temperature difference `temp_diff` | Process temperature − air temperature | Characterizes the thermal gap around the process. |
| Mechanical power `power` | Torque × RPM × 2π / 60 | Estimates rotational mechanical power in watts. |
| Torque per RPM `torque_per_rpm` | Torque / (RPM + 0.000001) | Highlights combinations of heavy load and low speed. |
| Wear–torque interaction `strain` | Tool-use minutes × torque | Represents accumulated use together with current load. |
| Torque–speed product `power_factor` | Torque × RPM | Contains the same mechanical signal as `power` at a different scale. |
| Temperature–speed interaction `temp_rpm_interaction` | Temperature difference × RPM | Lets the model consider the thermal gap jointly with speed. |
| Tool wear band `tool_wear_severity` | 0–50, >50–100, >100–175, or >175 minutes, encoded 0–3 | Gives the model a coarse view of accumulated use. The boundaries are prototype settings. |
| High torque flag `is_high_torque` | 1 when torque exceeds the training 75th percentile | Identifies unusually high torque relative to the training data. |
| Low speed flag `is_low_speed` | 1 when RPM falls below the training 25th percentile | Identifies unusually low speed relative to the training data. |
| Overload indicator `overload_indicator` | 1 when both high torque and low speed flags are set | Marks the joint high-torque and low-speed pattern for the classifier. |

The two reference cutoffs for the documented baseline are 46.8 N·m and 1,422 rpm. They describe the training split. A Novella pilot would establish its own operating ranges. [Feature calculations](../src/features/engineer.py) · [Configuration](../config/config.yaml)

## Reading an assessment

- **Failure probability** is the calibrated estimate for the supplied reading under the benchmark model. The app flags a reading for review at 50% or above.
- **Risk score** is `100 × probability^0.85`, rounded to one decimal. Low, moderate, high, and critical bands indicate review priority. The bands use cutoffs of 30, 60, and 80 on the score scale.
- **SHAP contributions** show how each original input raised or lowered the calibrated model estimate in percentage points. The reference is the mean prediction across 64 sampled training readings. To calculate contributions, the system evaluates every subset of the six original inputs, fills the other inputs from a reference reading, and calculates the derived features again. The six displayed contributions account for the derived features through their original inputs. Reference plus contributions equals the result before rounding. Contributions describe the model's use of the readings. Inspect the equipment to confirm a physical cause. [Local explanation code](../src/explainability/local.py) · [SHAP exact enumeration](https://shap.readthedocs.io/en/stable/generated/shap.ExactExplainer.html)

## Evaluation to present

The equipment dashboard opens on the held-out test set. Switch to Training to inspect the data used for fitting. Filter the table to view recorded failures, missed failures, false alarms, or all readings. The chart compares mean absolute SHAP values from samples of up to 16 failed and 16 normal readings per split. It shows contribution sizes. Select a row to see the signed breakdown. Benchmark model comparisons use the held-out test results below.

| Test outcome | Count |
| --- | ---: |
| Failure flagged | 46 |
| Failure missed | 5 |
| Normal reading flagged | 4 |
| Normal reading left unflagged | 1,445 |

Precision measures how many flags corresponded to a recorded failure. Recall measures how many recorded failures were flagged. On this test set a rule that always returns normal would earn 96.6% accuracy and detect zero failures, so the presentation emphasizes precision, recall, F1, and average precision. The benchmark labels describe recorded failure at an observation. Warning lead time, performance across shifts, and the production consequences of missed alerts require a plant trial. [Evaluation record](../reports/metrics.json)
