from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st


@st.cache_data(show_spinner=False)
def load_violation_dataframe(csv_path: str, modified_time: float) -> pd.DataFrame:
    del modified_time
    dataframe = pd.read_csv(csv_path)
    if dataframe.empty:
        return dataframe

    dataframe["timestamp_epoch"] = dataframe["timestamp_epoch"].astype(int)
    dataframe["worker_id"] = dataframe["worker_id"].astype(str)
    dataframe["timestamp"] = pd.to_datetime(
        dataframe["timestamp_epoch"],
        unit="s",
    )
    return dataframe.sort_values("timestamp_epoch")


def build_recent_violation_series(dataframe: pd.DataFrame) -> pd.DataFrame:
    if dataframe.empty:
        return pd.DataFrame(columns=["timestamp", "violations"])

    latest_epoch = int(dataframe["timestamp_epoch"].max())
    recent = dataframe[dataframe["timestamp_epoch"] >= latest_epoch - 30].copy()
    if recent.empty:
        return pd.DataFrame(columns=["timestamp", "violations"])

    grouped = (
        recent.groupby("timestamp_epoch")
        .size()
        .reset_index(name="violations")
    )
    grouped["timestamp"] = pd.to_datetime(grouped["timestamp_epoch"], unit="s")
    return grouped[["timestamp", "violations"]]


def build_worker_violation_counts(dataframe: pd.DataFrame) -> pd.DataFrame:
    if dataframe.empty:
        return pd.DataFrame(columns=["worker_id", "violations"])

    grouped = (
        dataframe.groupby("worker_id")
        .size()
        .reset_index(name="violations")
        .sort_values(["violations", "worker_id"], ascending=[False, True])
    )
    return grouped


def render_graphs_view(selected_csv_path: str | None) -> None:
    st.subheader("Violation Analytics")

    if not selected_csv_path:
        st.info("No CSV session available yet. Start monitoring to generate one.")
        return

    csv_path = Path(selected_csv_path)
    if not csv_path.exists():
        st.warning("Selected CSV file does not exist.")
        return

    dataframe = load_violation_dataframe(
        str(csv_path),
        csv_path.stat().st_mtime,
    )
    if dataframe.empty:
        st.info("Selected CSV is empty. Run monitoring to generate violation events.")
        return

    st.caption(f"Source file: {csv_path.name}")

    line_data = build_recent_violation_series(dataframe)
    st.markdown("#### Violations Over Time (Last 30 Seconds)")
    if line_data.empty:
        st.info("No logged violations in the latest 30 seconds.")
    else:
        st.line_chart(line_data.set_index("timestamp"))

    worker_data = build_worker_violation_counts(dataframe)
    st.markdown("#### Violations by Worker")
    if worker_data.empty:
        st.info("No worker violations available yet.")
    else:
        st.bar_chart(worker_data.set_index("worker_id"))
