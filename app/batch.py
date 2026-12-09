"""CSV prediction view."""

import pandas as pd
import streamlit as st

from src.inference.service import predict_csv


def render_batch(artifacts, config):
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
