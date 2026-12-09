"""CSV prediction view."""

import pandas as pd
import streamlit as st

from app.explanation import render_explanation
from src.inference.service import explain_reading, predict_csv


def render_batch(artifacts, config, model_version):
    with st.expander("Score a CSV"):
        st.caption("Use the AI4I headers, including Type and the five sensor readings.")
        upload = st.file_uploader("Telemetry CSV", type=["csv"])
        if upload is None:
            return
        try:
            frame = pd.read_csv(upload)
            scored = predict_csv(frame, artifacts, config)
        except (UnicodeError, ValueError) as exc:
            st.error(f"Could not score the file. {exc}")
            return
        except Exception:
            st.error("The model could not score this file. Check the training setup and try again.")
            return

        flagged = int(scored["prediction"].eq("FAILURE").sum())
        st.write(f"{len(scored):,} readings scored. {flagged:,} flagged at the model threshold.")
        st.dataframe(scored.head(20), hide_index=True)
        st.download_button(
            "Download all results", scored.to_csv(index=False),
            file_name="failure-estimates.csv", mime="text/csv",
        )
        with st.form("explain_csv_reading"):
            highest_risk_row = int(scored["failure_probability"].to_numpy().argmax()) + 1
            row = st.number_input(
                "CSV data row to explain", min_value=1, max_value=len(frame),
                value=highest_risk_row, step=1,
                help="Rows start at 1 after the CSV header.",
            )
            explain = st.form_submit_button("Explain CSV reading")
        selection = (model_version, upload.file_id, row)
        if explain:
            st.session_state.pop("csv_explanation", None)
            try:
                with st.spinner("Calculating SHAP contributions..."):
                    result = explain_reading(frame.iloc[row - 1:row], artifacts, config)
            except ValueError as exc:
                st.warning(str(exc))
            else:
                st.session_state["csv_explanation"] = (selection, result)
        saved = st.session_state.get("csv_explanation")
        if saved is not None and saved[0] == selection:
            st.caption(f"SHAP explanation for CSV data row {row}")
            render_explanation(saved[1], config)
