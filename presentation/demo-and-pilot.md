# Demo and pilot guide for Novella

The demo takes about three minutes. It shows an assessment for two equipment readings, the same readings in a CSV batch, and the evaluation behind the model.

## Prepare the dashboard

Start the Streamlit app from the repository root using the [setup instructions](../README.md#quick-start). Use the baseline model. The outputs below were checked against that model and the two selected AI4I test rows.

## Single reading walkthrough

| Form field | Low-risk example · AI4I UDI 4331 | Flagged example · AI4I UDI 4259 |
| --- | ---: | ---: |
| Air temperature (K) | 301.5 | 302.7 |
| Process temperature (K) | 309.8 | 311.1 |
| Rotational speed (rpm) | 1549 | 1297 |
| Torque (Nm) | 38.5 | 60.7 |
| Tool wear (min) | 81 | 125 |
| Product type | L | M |
| **Failure probability shown** | **0.04%** | **94.12%** |
| **Risk score shown** | **0.1 / 100** | **95.0 / 100** |

1. Enter the low-risk example and click **Estimate failure risk**. The dashboard opens on **Held-out test** and shows the equipment readings labelled as failed. Open **Your reading and SHAP explanation** to see that the submitted example is below the review threshold.
2. Click **Edit sensor readings**, enter the flagged example, and click again. Open its SHAP explanation and compare the reference probability with the calibrated estimate. Point to the largest signed contribution and its input value.
3. Explain that the AI4I labels are normal for row 4331 and failure for row 4259. These rows illustrate the interface. Use the full test set to discuss performance.

For the flagged example, the reference is 3.26% and the prediction is 94.12%. The largest increases come from air temperature (+40.72 percentage points) and torque (+34.52 points). A technician would review the operating context before deciding what to inspect.

On the equipment dashboard, change **Show equipment** to **Missed failures** to see the five held-out failures the model missed. The **SHAP feature importance** chart compares the typical contribution size for sampled failed and normal readings. Switch to **Training** to show the same views for the model's fitting data.

## CSV walkthrough

Save these three lines as a CSV and upload it under **Score a CSV**. The app scores two readings, flags one at the current threshold, and offers **Download all results**.

```csv
Type,Air temperature [K],Process temperature [K],Rotational speed [rpm],Torque [Nm],Tool wear [min]
L,301.5,309.8,1549,38.5,81
M,302.7,311.1,1297,60.7,125
```

Choose CSV data row 2 and click **Explain CSV reading** to see the same feature contributions for the flagged example. Open **Model performance** to show the source of the headline results. The [evaluation record](../reports/metrics.json) includes the counts behind the on-screen scores.

## Why try it on one Novella station

| Operational need | How a pilot would address it |
| --- | --- |
| Decide which equipment to review first | Use the risk score to rank readings for a maintenance lead and record which alerts prompted a useful inspection. |
| Test the workflow using available data | Begin with one CSV export format. Keep the station ID and timestamp for joining with maintenance records. |
| Check whether the warnings arrive in time | Define the warning window with operators and measure the elapsed time from a useful flag to the associated event. |
| Control the cost of review | Track alerts per shift, false alarms, missed failures, review time, and the downtime associated with labelled events. Use site costs when estimating value. |

## Pilot scope and measurements

1. **Choose a station.** Start with a station that has comparable measurements and reliable event records. A motor test stand or a rotating assembly station could be a candidate, subject to Novella's equipment and available signals.
2. **Agree on the outcome.** Define the failure or downtime event, the minimum time staff need to act, and which alerts count as useful. Keep equipment events and product-quality rejects identifiable so each can be evaluated with appropriate labels.
3. **Align the records.** Request timestamped readings, asset and station IDs, operating state, product or process variant, maintenance actions, and the start, end, and confirmed cause of downtime. Align data units and record when tooling or components were replaced.
4. **Validate on later shifts.** Train with earlier records and evaluate on later records, keeping readings from the same event together. Measure alert frequency, failure recall, and warning lead time by machine and operating condition.
5. **Review in shadow mode.** Log suggested alerts for staff review and keep existing maintenance procedures in force. Before wider use, review whether the alert workload is acceptable, whether explanations help technicians, and whether the observed lead time supports action.

For a business case, compare observed downtime costs and available warning time with inspection effort, false-alarm costs, and the cost of running the system. The benchmark establishes model performance on synthetic data. Savings would be evaluated using Novella's own records.

## Questions evaluators may ask

**Why did you choose Random Forest?** It scored 0.8211 on validation F1, compared with 0.7917 for HistGradientBoosting in the baseline. F1 weighs missed failures and false alarms through recall and precision.

**What information can an operator act on today?** The reading, estimated failure probability, risk band, and review flag provide a starting point for inspection. A pilot should test how operators use these alongside maintenance logs and operating procedures.

**Where are the explanations requested in the brief?** The **Why this prediction?** chart shows how each input raised or lowered the calibrated estimate. The same explanation is available for one selected CSV row at a time. A plant trial would check whether these explanations help staff decide what to inspect.

**Will the system tell us how many hours remain before a breakdown?** The prototype scores the operating reading against the benchmark failure label. For a forecast horizon, a pilot would label earlier readings by whether a failure followed within an agreed warning window.

**How would you choose the alert threshold?** The current demo uses 50%. For Novella, review likely alert volume and recall on local validation data, then choose a threshold using the review capacity and the impact of missed failures. Check the chosen threshold on later data.

**Why use AI4I before using company data?** The Project 4 brief specifies AI4I so the team can develop and evaluate the workflow publicly. Novella's telemetry is needed for equipment-specific validation and deployment decisions. [UCI dataset description](https://archive.ics.uci.edu/dataset/601/ai4i%2B2020%2Bpredictive%2Bmaintenance%2Bdataset)
