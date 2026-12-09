"""Show recorded failures, model alerts, and split-level SHAP importance."""

import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score, precision_recall_curve

from app.explanation import render_explanation
from src.inference.service import explain_reading
from src.reporting.equipment import score_equipment_split, split_shap_importance


@st.cache_data(max_entries=4, show_spinner=False)
def _scored_split(split, model_version, dataset_version, project_root, _artifacts, _config):
    return score_equipment_split(split, _artifacts, _config, project_root)


@st.cache_data(max_entries=4, show_spinner=False)
def _importance(split, model_version, sample_size, _scored, _artifacts, _config):
    return split_shap_importance(_scored, _artifacts, _config, sample_size)


@st.cache_data(max_entries=32, show_spinner=False)
def _record_explanation(model_version, record_index, _row, _artifacts, _config):
    return explain_reading(_row, _artifacts, _config)


def render_dashboard(artifacts, config, project_root, model_version, sample_size):
    st.header("Benchmark equipment readings")
    st.caption("These counts summarize the selected AI4I split.")
    view = st.radio(
        "Dataset split", ["Held-out test", "Training"], horizontal=True, key="equipment_split",
    )
    split = "test" if view == "Held-out test" else "train"
    source = config["data"]
    dataset_path = project_root / source["raw_dir"] / source["dataset_filename"]
    try:
        version = dataset_path.stat().st_mtime_ns
        with st.spinner("Scoring equipment readings..."):
            scored = _scored_split(split, model_version, version, project_root, artifacts, config)
    except (OSError, ValueError) as exc:
        st.warning(f"The equipment dashboard could not open this dataset. {exc}")
        return

    actual = scored["recorded_failure"]
    alerted = scored["prediction"].eq("FAILURE")
    missed = actual & ~alerted
    false_alarms = ~actual & alerted
    st.write(
        f"**{len(scored):,} equipment readings.** "
        + ("Use this split to evaluate the model." if split == "test" else "The model was fitted on this split.")
    )
    first, second, third = st.columns(3)
    first.metric("Recorded failures", f"{actual.sum():,}")
    second.metric("Model alerts", f"{alerted.sum():,}")
    third.metric("Missed failures", f"{missed.sum():,}")
    st.caption(
        f"The model flagged {(actual & alerted).sum():,} recorded failures and raised "
        f"{false_alarms.sum():,} false alarms at its {config['prediction']['probability_threshold']:.0%} threshold."
    )

    filter_name = st.selectbox(
        "Show equipment", ["Recorded failures", "Model alerts", "Missed failures", "False alarms", "All readings"],
        key="equipment_filter",
    )
    filters = {
        "Recorded failures": actual, "Model alerts": alerted, "Missed failures": missed,
        "False alarms": false_alarms,
    }
    visible = (scored if filter_name == "All readings" else scored.loc[filters[filter_name]])
    visible = visible.sort_values("failure_probability", ascending=False, kind="stable")
    _render_records(visible, config, artifacts, model_version, split, filter_name)
    _render_evaluation(scored, config["prediction"]["probability_threshold"])

    st.subheader("SHAP feature importance")
    try:
        with st.spinner("Calculating feature importance for this split..."):
            importance, counts = _importance(split, model_version, sample_size, scored, artifacts, config)
    except ValueError as exc:
        st.warning(str(exc))
        return
    _render_importance(importance, counts, config)


def _render_evaluation(scored, threshold):
    import altair as alt

    st.subheader("Model performance at the alert threshold")
    outcomes = ["Normal", "False alarm", "Missed failure", "Failure flagged"]
    counts = scored["review_status"].value_counts().reindex(outcomes, fill_value=0)
    matrix = pd.DataFrame({
        "Outcome": outcomes,
        "Recorded condition": ["Normal", "Normal", "Failed", "Failed"],
        "Model decision": ["No alert", "Alert", "No alert", "Alert"],
        "Readings": counts.to_numpy(),
    })
    cells = alt.Chart(matrix).encode(
        x=alt.X(
            "Model decision:N", title="Model decision", sort=["No alert", "Alert"],
            axis=alt.Axis(labelAngle=0),
        ),
        y=alt.Y("Recorded condition:N", title="Recorded", sort=["Normal", "Failed"]),
        tooltip=["Recorded condition", "Model decision", "Outcome", "Readings"],
    )
    background = cells.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.condition(
            alt.FieldOneOfPredicate(field="Outcome", oneOf=["False alarm", "Missed failure"]),
            alt.value("#F2D4CC"),
            alt.value("#D0E7DF"),
        ),
    )
    labels = cells.mark_text(fontSize=17, fontWeight="bold", color="#1C2A26").encode(
        text=alt.Text("Readings:Q", format=",d"),
    )
    st.altair_chart((background + labels).properties(height=170), use_container_width=True)
    st.caption(f"The confusion matrix compares recorded outcomes with alerts at a {threshold:.0%} threshold.")

    actual = scored["recorded_failure"]
    probabilities = scored["failure_probability"]
    precision, recall, _ = precision_recall_curve(actual, probabilities)
    curve = pd.DataFrame({"Recall": recall, "Precision": precision, "Step": range(len(recall))})
    flagged = probabilities.ge(threshold)
    true_positives = (actual & flagged).sum()
    operating_point = pd.DataFrame({
        "Recall": [true_positives / max(1, actual.sum())],
        "Precision": [true_positives / max(1, flagged.sum())],
    })
    x = alt.X("Recall:Q", axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 1]))
    y = alt.Y("Precision:Q", axis=alt.Axis(format=".0%"), scale=alt.Scale(domain=[0, 1]))
    tooltip = [alt.Tooltip("Recall:Q", format=".1%"), alt.Tooltip("Precision:Q", format=".1%")]
    line = alt.Chart(curve).mark_line(color="#146456").encode(
        x=x, y=y, order="Step:Q", tooltip=tooltip,
    )
    point = alt.Chart(operating_point).mark_circle(color="#AE452D", size=110, opacity=1).encode(
        x=x, y=y, tooltip=tooltip,
    )
    prevalence = pd.DataFrame({"Failure rate": [actual.mean()]})
    baseline = alt.Chart(prevalence).mark_rule(color="#687873", strokeDash=[5, 4]).encode(
        y="Failure rate:Q", tooltip=[alt.Tooltip("Failure rate:Q", format=".1%")],
    )
    st.subheader("Precision–recall curve")
    st.altair_chart((baseline + line + point).properties(height=250), use_container_width=True)
    st.caption(
        f"Average precision: {average_precision_score(actual, probabilities):.3f}. "
        f"The dot marks the {threshold:.0%} alert threshold. The dashed line marks the recorded failure rate."
    )


def _render_records(visible, config, artifacts, model_version, split, filter_name):
    if visible.empty:
        st.info("There are no readings in this view.")
        return

    id_column = next((column for column in ("UDI", "UID") if column in visible), None)
    ids = visible[id_column].astype(str) if id_column else visible.index.astype(str)
    table = pd.DataFrame({
        "Record ID": ids,
        "Recorded condition": visible["recorded_failure"].map({True: "Failed", False: "Normal"}),
        "Model result": visible["review_status"],
        "Failure probability": visible["failure_probability"] * 100,
    })
    st.caption(f"Showing {len(table):,} readings. Select a row to see its individual SHAP explanation.")
    selection = st.dataframe(
        table, hide_index=True, height=290,
        key=f"equipment_records_{model_version}_{split}_{filter_name}",
        on_select="rerun", selection_mode="single-row",
        column_config={"Failure probability": st.column_config.NumberColumn(format="%.2f%%")},
    )
    if selection.selection.rows:
        position = selection.selection.rows[0]
        row = visible.iloc[position:position + 1]
        with st.spinner("Explaining the selected equipment reading..."):
            try:
                explanation = _record_explanation(model_version, row.index[0], row, artifacts, config)
            except ValueError as exc:
                st.warning(str(exc))
                return
        st.caption(f"Record {table.iloc[position]['Record ID']}")
        render_explanation(explanation, config)


def _render_importance(importance, counts, config):
    import altair as alt

    labels = {
        field: settings["label"].partition(" (")[0]
        for field, settings in config["sensor_inputs"].items()
    }
    labels["type"] = "Product type"
    data = importance.rename(columns=labels).rename_axis("Recorded failure").reset_index().melt(
        id_vars="Recorded failure", var_name="Input", value_name="Mean absolute SHAP",
    )
    data["Recorded condition"] = data["Recorded failure"].map({True: "Failed", False: "Normal"})
    order = data.sort_values("Mean absolute SHAP", ascending=False)["Input"].drop_duplicates().tolist()
    chart = alt.Chart(data).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("Mean absolute SHAP:Q", title="Average contribution size (pp)", axis=alt.Axis(tickCount=6)),
        y=alt.Y("Input:N", title=None, sort=order, axis=alt.Axis(labelLimit=145, labelOverlap=False)),
        yOffset="Recorded condition:N",
        color=alt.Color(
            "Recorded condition:N", title=None, legend=alt.Legend(orient="bottom"),
            scale=alt.Scale(domain=["Failed", "Normal"], range=["#AE452D", "#146456"]),
        ),
        tooltip=[
            alt.Tooltip("Input:N"),
            alt.Tooltip("Recorded condition:N"),
            alt.Tooltip("Mean absolute SHAP:Q", title="Average contribution size (pp)", format=".2f"),
        ],
    ).properties(height=300)
    st.altair_chart(chart, use_container_width=True)
    st.caption(
        f"SHAP values were calculated for a sample of {counts.get(True, 0)} failed and "
        f"{counts.get(False, 0)} normal readings from this split. Longer bars mean larger effects "
        "on model predictions. Select a record above to see which inputs raised or lowered its estimate."
    )
