"""Summarize the association between tool wear and recorded failure."""

from typing import Any, Dict

import numpy as np
import pandas as pd


def tool_wear_failure_profile(
    df: pd.DataFrame, target_col: str, bin_width: int = 20
) -> pd.DataFrame:
    """Measure how the failure rate rises with accumulated tool wear.

    This replaces what used to be a randomly generated curve. Binning the real
    dataset gives a defensible basis for a replacement interval instead of an
    asserted one.

    Args:
        df: The raw dataset.
        target_col: Name of the failure column.
        bin_width: Width of each tool-wear bucket, in minutes.

    Returns:
        One row per bucket with ``assets``, ``failures``, ``failure_rate`` and,
        where the column exists, the tool-wear-specific ``twf`` count.
    """
    wear_col = "Tool wear [min]"
    frame = df[[wear_col, target_col]].copy()
    if "TWF" in df.columns:
        frame["TWF"] = df["TWF"]

    if frame.empty:
        return pd.DataFrame()

    upper = max(bin_width, int(np.ceil(frame[wear_col].max() / bin_width) * bin_width))
    edges = list(range(0, upper + bin_width, bin_width))
    frame["bucket"] = pd.cut(frame[wear_col], bins=edges, right=True, include_lowest=True)

    agg = {"assets": (target_col, "size"), "failures": (target_col, "sum")}
    if "TWF" in frame.columns:
        agg["twf"] = ("TWF", "sum")

    grouped = frame.groupby("bucket", observed=True).agg(**agg).reset_index()
    # .map over a categorical returns a categorical; cast so the midpoints
    # can be compared and plotted numerically.
    grouped["wear_midpoint"] = grouped["bucket"].map(
        lambda b: (b.left + b.right) / 2
    ).astype(float)
    grouped["failure_rate"] = grouped["failures"] / grouped["assets"] * 100
    if "twf" in grouped.columns:
        grouped["twf_rate"] = grouped["twf"] / grouped["assets"] * 100
    return grouped


def recommended_change_point(profile: pd.DataFrame) -> Dict[str, Any]:
    """Derive a tool-change threshold from the measured wear profile.

    Picks the first bucket whose failure rate exceeds twice the rate of the
    healthy region, then reports what changing the tooling at that point would
    have avoided across the dataset.

    Args:
        profile: Output of :func:`tool_wear_failure_profile`.

    Returns:
        A dict with the threshold and the avoidable-failure arithmetic, or an
        empty dict if no clear change point exists.
    """
    if profile.empty:
        return {}

    baseline = float(profile["failure_rate"].head(len(profile) // 2).mean())
    elevated = profile[profile["failure_rate"] > baseline * 2]
    if elevated.empty:
        return {}

    first = elevated.iloc[0]
    threshold = max(0, int(first["bucket"].left))

    after = profile[profile["wear_midpoint"] > threshold]
    if "twf" in profile.columns:
        avoidable = int(after["twf"].sum())
        total = int(profile["twf"].sum())
        kind = "tool-wear failures"
    else:
        avoidable = int(after["failures"].sum())
        total = int(profile["failures"].sum())
        kind = "failures"

    return {
        "threshold": threshold,
        "baseline_rate": baseline,
        "elevated_rate": float(first["failure_rate"]),
        "avoidable": avoidable,
        "total": total,
        "share": (avoidable / total * 100) if total else 0.0,
        "kind": kind,
    }
