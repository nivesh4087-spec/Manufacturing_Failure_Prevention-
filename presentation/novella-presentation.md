# Manufacturing failure prediction for Novella

Use each section as one slide. The quoted lines are speaking cues. The [technical guide](system-pipeline-and-features.md) and [demo guide](demo-and-pilot.md) provide supporting detail.

## 1 Predictive maintenance for ceiling-fan production

- Classify equipment readings by estimated machine-failure risk.
- Give production and maintenance teams a review queue for readings that cross an alert threshold.
- Demonstrate the workflow on the public AI4I benchmark before validating it on Novella telemetry.

> We built a prototype that takes a machine reading and shows whether it deserves maintenance review.

## 2 The problem Novella asked us to address

- The Project 4 brief identifies interrupted production and higher maintenance costs as consequences of equipment failure.
- It asks for early identification of high-risk conditions and an explanation of what contributed to the model's prediction.
- It specifies AI4I for initial development and proposes using company data later for validation and adaptation.

> A maintenance team needs two things from an alert. It needs to know which reading to review and what evidence can guide the inspection.

## 3 What the system does today

| App feature | How someone uses it |
| --- | --- |
| Equipment dashboard | Switch between held-out test and training data. Filter for recorded failures, model alerts, missed failures, and false alarms. Compare SHAP feature importance for failed and normal readings. |
| Single-reading assessment | Enter five sensor readings and the product type. Review the probability, risk score, and signed SHAP contributions. |
| CSV scoring | Score a batch, see how many readings were flagged, explain a specific row, and download all results. |
| Model performance | See the held-out precision, recall, F1, and average precision for the trained model. |

> A technician can assess one reading during a check. A maintenance planner can score a shift export and sort the downloaded rows for review.

## 4 The prediction pipeline

**Training** · AI4I CSV → schema and label checks → train, validation, and test split → derived features and scaling → class-weighted models → validation selection → calibration → held-out evaluation.

**In the app** · Sensor form or CSV → validation → saved feature processing → calibrated Random Forest → probability, risk score, and SHAP contributions for a selected reading.

> The app reuses the transformations fitted during training. The held-out set is reserved for evaluation after model selection.

## 5 What the model looks at

- The five measured inputs are air temperature, process temperature, rotational speed, torque, and tool wear. Product type provides context.
- Ten derived values capture combinations such as the process-to-air temperature difference, mechanical power, and wear under torque.
- The model learns associations with the machine-failure label. A high score can support a maintenance review while the technician investigates the physical cause.

> High torque during low-speed operation can be worth reviewing. The model can consider that combination alongside the other readings.

## 6 What the model achieved

- The calibrated Random Forest caught **46 of 51** failures and raised **4 false alarms** on 1,500 held-out AI4I readings.
- Precision was **92.0%**, recall was **90.2%**, F1 was **0.911**, average precision was **0.928**, and ROC-AUC was **0.981**.
- The dataset is synthetic. These results measure how the prototype performs on the benchmark. See the [recorded evaluation](../reports/metrics.json) and [UCI dataset description](https://archive.ics.uci.edu/dataset/601/ai4i%2B2020%2Bpredictive%2Bmaintenance%2Bdataset).

> The four false alarms show the cost of reviews that turn out to be unnecessary. The five missed failures show why the alert policy needs plant validation.

## 7 How this maps to the brief

| Project 4 requirement | Current evidence |
| --- | --- |
| Explore the data and address the rare failure class | Data checks, exploratory plots, and class-weighted training. |
| Compare classifiers and report failure-focused metrics | The baseline compares Random Forest and HistGradientBoosting. The search profile also includes Logistic Regression. The requested XGBoost comparison remains open. |
| Provide a dashboard with early warnings | The app flags readings at the configured probability threshold and supports manual and CSV scoring. A useful warning lead time on a production line remains to be measured. |
| Explain contributions to individual predictions | The dashboard shows exact SHAP contributions to the calibrated estimate. The largest contribution is called out with its reading, direction, and size. Plant validation should check that the explanations help technicians. |
| Transfer the approach to ceiling-fan production | A proposed pilot starts with one Novella station and validates the model on its telemetry and maintenance events. |

> Each assessment shows which inputs raised or lowered the estimate. The pilot should check whether those explanations guide useful inspections.

## 8 Live demo

1. Submit a [verified demo reading](demo-and-pilot.md#single-reading-walkthrough) to open the dashboard. Compare actual test failures with model alerts, then review the SHAP chart and the submitted reading's explanation.
2. Upload both readings together and explain the flagged CSV row.
3. Use the held-out confusion matrix to show the missed failures and false alarms. On the precision–recall curve, point to the current 50% threshold and the recorded failure-rate baseline.

> The demo uses two held-out benchmark readings. The full test set provides the performance estimate.

## 9 Why Novella would use it

- **Prioritize maintenance attention.** Sort recorded readings by estimated failure risk and review the highest-risk equipment first.
- **Start from a CSV export.** Try the workflow on a single station with existing logs or manual readings.
- **Measure the trade-off.** Track useful warning time, false alarms per shift, missed failures, and the work required to review alerts.

> The case for a pilot is whether the alerts give staff enough time to inspect equipment and whether the review workload is manageable.

## 10 Proposed pilot

- Choose one station with reliable readings and timestamped maintenance records.
- Pair sensor readings with downtime and maintenance events. Agree what counts as a failure and how far ahead a warning must arrive.
- Run in shadow mode. Let the system log suggested alerts while staff follow existing procedures and record whether each alert would have helped.

> Start with one station, validate on later shifts, and use the results to decide whether a broader rollout is worthwhile.

## 11 What we are asking for

Ask Novella to identify one candidate station, an owner in maintenance, and a sample export of readings and logged failure events. Agree on a useful warning window and how many alerts a shift team can reasonably review.

> The next decision is whether we can run a small, measurable trial on representative Novella data.
