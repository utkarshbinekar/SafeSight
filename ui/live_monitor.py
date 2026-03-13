from __future__ import annotations

import tempfile
import time

import cv2
import streamlit as st

from ui.assets import load_default_image
from ui.components import SidebarConfig, draw_status_alerts


def apply_zone(detector, zone_mode: str, zone_input: str) -> None:
    """
    Applies the zone configuration to the detector.

    - "auto":   set_zone_mode("auto") — ZoneDetector infers zone each frame
    - "manual": parse zone_input, call set_zone() + set_zone_mode("manual")
    - "off":    clear the zone entirely — no polygon drawn or enforced
    """
    if zone_mode == "off":
        detector.clear_zone()
        detector.set_zone_mode("manual")   # manual with no polygon = effectively off
    elif zone_mode == "manual":
        try:
            pts = []
            for line in zone_input.strip().split("\n"):
                x, y = map(int, line.split(","))
                pts.append((x, y))
            detector.set_zone(pts, source="MANUAL")
            detector.set_zone_mode("manual")
        except Exception:
            st.warning("Invalid zone input — check format (x,y per line).")
    else:
        detector.set_zone_mode("auto")


def open_video_source(sidebar: SidebarConfig):
    if sidebar.source_type == "Upload video":
        if sidebar.uploaded_file is None:
            st.warning("Upload a video first.")
            st.stop()
        tmp = tempfile.NamedTemporaryFile(delete=False)
        tmp.write(sidebar.uploaded_file.getbuffer())
        return cv2.VideoCapture(tmp.name)
    return cv2.VideoCapture(0)


def update_metrics(metrics_row, result) -> None:
    # Mirror zone_source + zone_mode into session state so header pill syncs
    st.session_state.zone_source = result.zone_source

    metrics_row.empty()
    with metrics_row.container():
        cols = st.columns(6)
        cols[0].metric("Workers",    result.total_workers)
        cols[1].metric("Violations", result.violation_count)
        cols[2].metric("Safe",       result.safe_count)
        cols[3].metric("Zone",       result.zone_intrusion_count)
        cols[4].metric("FPS",        f"{result.fps:.1f}")
        cols[5].metric("Zone src",   result.zone_source)


def maybe_send_email(alerter, alerter_ready: bool, result) -> None:
    if not (alerter_ready and st.session_state.alerts_enabled):
        return
    try:
        sent = alerter.notify_if_needed(result)
        if sent:
            st.session_state.alert_email_count += 1
            st.session_state.alert_last_sent = time.strftime("%H:%M:%S")
            st.session_state.alert_last_error = None
    except Exception as exc:
        st.session_state.alert_last_error = str(exc)


def render_idle_state(video_placeholder, alert_box) -> None:
    video_placeholder.markdown(
        "<div class='empty-feed'>Start monitoring to display the live safety stream.</div>",
        unsafe_allow_html=True,
    )
    draw_status_alerts(alert_box, [])


def run_monitoring_loop(
    detector,
    sidebar: SidebarConfig,
    video_placeholder,
    metrics_row,
    alert_box,
    alerter,
    alerter_ready: bool,
) -> None:
    if detector.voice:
        detector.voice_enabled = st.session_state.voice_enabled
        detector.voice.set_repeat_interval(sidebar.zone_repeat_interval)
        if st.session_state.voice_enabled:
            detector.voice.enable()
        else:
            detector.voice.disable()

    # Pass zone_mode + raw input — apply_zone handles both modes
    apply_zone(detector, sidebar.zone_mode, sidebar.zone_input)

    cap = open_video_source(sidebar)

    if not cap.isOpened():
        st.error("Cannot open video source.")
        st.stop()

    while st.session_state.running:
        ret, frame = cap.read()
        if not ret:
            break

        result = detector.process_frame(frame)
        st.session_state.frames_processed += 1

        maybe_send_email(alerter, alerter_ready, result)

        rgb = cv2.cvtColor(result.frame, cv2.COLOR_BGR2RGB)
        video_placeholder.image(rgb, channels="RGB", use_column_width=True)

        update_metrics(metrics_row, result)

        st.session_state.alerts = (
            list(reversed(result.alerts)) + st.session_state.alerts
        )[:10]
        draw_status_alerts(alert_box, st.session_state.alerts)

        time.sleep(0.01)

    cap.release()
    st.session_state.running = False
    st.success("Monitoring stopped.")