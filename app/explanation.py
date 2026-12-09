"""Display local SHAP contributions in failure-probability units."""

import pandas as pd
import streamlit as st


def render_explanation(explanation, config):
    import altair as alt

    st.subheader("Why this prediction?")
    reference = explanation["reference_probability"]
    probability = explanation["probability"]
    st.markdown(f"**Reference probability {reference:.2%} → This reading {probability:.2%}**")
    st.caption(
        "SHAP values show how each input moved the model's estimate from the reference. "
        "Positive values raise estimated risk and negative values lower it."
    )

    grades = {code: grade for grade, code in config["preprocessing"]["type_encoding"].items()}
    rows = []
    ranked = sorted(explanation["contributions"].items(), key=lambda item: -abs(item[1]))
    for field, impact in ranked:
        value = explanation["values"][field]
        if field == "type":
            label = "Product type"
            reading = grades[value]
        else:
            label, _, unit = config["sensor_inputs"][field]["label"].partition(" (")
            reading = f"{value:g} {unit.rstrip(')')}".rstrip()
        rows.append({
            "Input": label,
            "Reading": reading,
            "Change": 100 * impact,
            "Direction": "Raises risk" if impact > 0 else "Lowers risk" if impact < 0 else "No change",
        })
    data = pd.DataFrame(rows)
    palette = {"Raises risk": "#AE452D", "Lowers risk": "#146456", "No change": "#687873"}
    directions = [direction for direction in palette if direction in data["Direction"].values]

    strongest = rows[0]
    if abs(strongest["Change"]) >= 0.005:
        direction = "up" if strongest["Change"] > 0 else "down"
        st.markdown(
            f"**Largest effect:** {strongest['Input']} ({strongest['Reading']}) "
            f"moved the estimate {direction} by {abs(strongest['Change']):.2f} percentage points."
        )

    chart = alt.Chart(data).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X(
            "Change:Q", title="Change in failure probability (pp)", axis=alt.Axis(tickCount=6),
        ),
        y=alt.Y(
            "Input:N", title=None, sort=list(data["Input"]),
            axis=alt.Axis(labelLimit=145, labelOverlap=False),
        ),
        color=alt.Color(
            "Direction:N", title=None,
            scale=alt.Scale(domain=directions, range=[palette[direction] for direction in directions]),
            legend=alt.Legend(orient="bottom"),
        ),
        tooltip=[
            alt.Tooltip("Input:N"),
            alt.Tooltip("Reading:N"),
            alt.Tooltip("Change:Q", title="Change (percentage points)", format="+.2f"),
        ],
    ).properties(height=270)
    st.altair_chart(chart, use_container_width=True)

    with st.popover("View contribution values"):
        table = data[["Input", "Reading", "Change"]].rename(columns={"Change": "Change (pp)"})
        table["Change (pp)"] = table["Change (pp)"].map(lambda value: f"{value:+.2f}")
        st.dataframe(table, hide_index=True)
    st.caption(
        f"The reference is the model's mean prediction on {explanation['reference_size']} "
        "AI4I training readings. The contributions describe model behavior for this reading. "
        "Confirm the physical cause through inspection."
    )
