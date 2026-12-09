"""Show recorded failures, model alerts, and split-level SHAP importance."""

import pandas as pd
import streamlit as st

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

    st.subheader("SHAP feature importance")
    try:
        with st.spinner("Calculating feature importance for this split..."):
            importance, counts = _importance(split, model_version, sample_size, scored, artifacts, config)
    except ValueError as exc:
        st.warning(str(exc))
        return
    _render_importance(importance, counts, config)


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
