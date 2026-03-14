from __future__ import annotations

from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
import streamlit as st

from alerts import ZoneIntrusionAlerter
from tracked_detector import TrackedSafeSightDetector
from ui.assets import load_page_icon
from ui.components import (
    render_feed_caption,
    render_header,
    render_sidebar,
)
from ui.graphs import render_graphs_view
from ui.live_monitor import render_idle_state, run_monitoring_loop
from ui.state import initialize_session_state
from ui.styles import APP_STYLES
from ui.zone_editor import render_zone_editor


load_dotenv()

try:
    alerter = ZoneIntrusionAlerter.from_env()
    ALERTER_READY = True
    ALERTER_MISSING = ""
except EnvironmentError as env_err:
    alerter = None
    ALERTER_READY = False
    ALERTER_MISSING = str(env_err)


st.set_page_config(
    page_title="SafeSight — PPE Monitor",
    page_icon=load_page_icon(),
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(APP_STYLES, unsafe_allow_html=True)

initialize_session_state()

# Path to the sign detection model (set to None to disable sign-based auto-zone)
SIGN_MODEL_PATH = "models/sign_best.pt"


@st.cache_resource
def load_detector(
    model_path: str,
    conf: float,
    source_type: str,
    session_epoch: int,
) -> TrackedSafeSightDetector:
    sign_path = SIGN_MODEL_PATH if Path(SIGN_MODEL_PATH).exists() else None
    if sign_path is None:
        st.warning(
            f"Sign model not found at '{SIGN_MODEL_PATH}' — "
            "Auto zone via sign detection is disabled. "
            "Place sign_best.pt in the models/ folder to enable it."
        )
    return TrackedSafeSightDetector(
        model_path=model_path,
        conf_threshold=conf,
        source_type=source_type,
        session_epoch=session_epoch,
        enable_voice=True,
        sign_model_path=sign_path,
        zone_mode="auto",           # always auto
    )


sidebar = render_sidebar(load_detector, alerter, ALERTER_READY, ALERTER_MISSING)

with st.container():
    st.markdown("<div class='app-shell'>", unsafe_allow_html=True)
    render_header(sidebar.use_manual_zone, ALERTER_READY)
    st.write("")

    if sidebar.view_mode == "Graphs":
        render_graphs_view(sidebar.selected_csv_path)
    else:
        if sidebar.zone_mode == "manual":
            render_zone_editor()

        left, right = st.columns([2.2, 1], gap="large")

        with left:
            metrics_row = st.empty()
            st.write("")
            feed_title, feed_caption = render_feed_caption(
                sidebar.source_type,
                sidebar.confidence,
            )
            st.subheader(feed_title)
            st.caption(feed_caption)
            video_placeholder = st.empty()

        with right:
            st.subheader("Active Alerts")
            alert_box = st.empty()

        if st.session_state.running:
            if not Path(sidebar.model_path).exists():
                st.error("Model file not found.")
                st.stop()

            detector = load_detector(
                sidebar.model_path,
                sidebar.confidence,
                sidebar.source_type,
                st.session_state.session_epoch,
            )
            # ── Surface sign-model load error visibly ──────────────
            zone_err = getattr(getattr(detector, 'detector', detector), 'zone_detector_error', None)
            if zone_err:
                st.error(f"⚠️ Sign model failed to load — Auto zone (sign) is disabled."
                    f"```{zone_err}```"
                    f"Check that `models/sign_best.pt` exists and is a valid YOLOv8 model."
                )
            # ───────────────────────────────────────────────────────
            run_monitoring_loop(
                detector=detector,
                sidebar=sidebar,
                video_placeholder=video_placeholder,
                metrics_row=metrics_row,
                alert_box=alert_box,
                alerter=alerter,
                alerter_ready=ALERTER_READY,
            )
        else:
            render_idle_state(video_placeholder, alert_box)

    st.write("")
    now = datetime.now().strftime("%b %d, %Y · %I:%M %p")
    st.markdown(
        f"<div class='footer-note'>Dashboard refreshed: {now}</div>",
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)
