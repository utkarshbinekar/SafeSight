from __future__ import annotations

from datetime import datetime
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
from PIL import Image, ImageOps
import streamlit as st

from detector import SafeSightDetector

APP_TITLE = "SafeSight | Industrial Safety Dashboard"
ASSETS_DIR = Path(__file__).resolve().parent / "assets" / "images"
DEFAULT_IMAGE = ASSETS_DIR / "test_results.png"
LOGO_IMAGE = ASSETS_DIR / "logo.svg"
PAGE_ICON_IMAGE = ASSETS_DIR / "page_icon.png"


def load_page_icon() -> Image.Image | str:
    if not PAGE_ICON_IMAGE.exists():
        return "🛡️"

    icon = Image.open(PAGE_ICON_IMAGE).convert("RGBA")
    return ImageOps.pad(icon, (256, 256), method=Image.Resampling.LANCZOS)


st.set_page_config(
    page_title="SafeSight — PPE Monitor",
    page_icon=load_page_icon(),
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&display=swap');

html, body, [class*="css"]  {
    font-family: 'Space Grotesk', sans-serif;
}

body {
    background: radial-gradient(1200px 600px at 10% 10%, #f0f7ff 0%, #f7f8fb 35%, #ffffff 70%);
}

.app-shell {
    padding: 1.5rem 2rem 3rem 2rem;
}

.title-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: 1.25rem 1.5rem;
    border-radius: 20px;
    background: linear-gradient(120deg, #0f172a 0%, #1e293b 55%, #0f172a 100%);
    color: #f8fafc;
    box-shadow: 0 18px 45px rgba(15, 23, 42, 0.25);
}

.title-bar h1 {
    font-size: 1.8rem;
    margin: 0;
}

.title-pill {
    background: rgba(248, 250, 252, 0.15);
    padding: 0.35rem 0.75rem;
    border-radius: 999px;
    font-size: 0.85rem;
    letter-spacing: 0.03em;
}

.card {
    background: #ffffff;
    border-radius: 18px;
    padding: 1.25rem;
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
    border: 1px solid rgba(15, 23, 42, 0.06);
}

.card h3 {
    margin-top: 0;
}

.metric-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 1rem;
}

.metric-card {
    background: #0f172a;
    color: #f8fafc;
    border-radius: 16px;
    padding: 1rem 1.25rem;
    position: relative;
    overflow: hidden;
}

.metric-card span {
    display: block;
    font-size: 0.85rem;
    color: rgba(248, 250, 252, 0.7);
}

.metric-card strong {
    font-size: 1.7rem;
}

.alert-pill {
    background: #fee2e2;
    color: #991b1b;
    padding: 0.35rem 0.65rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
}

.footer-note {
    color: #64748b;
    font-size: 0.85rem;
}

.logo-wrap {
    display: flex;
    gap: 0.75rem;
    align-items: center;
}

.logo-wrap img {
    width: 42px;
    height: 42px;
    border-radius: 12px;
    background: #0f172a;
    padding: 4px;
}

@media (max-width: 1200px) {
  .metric-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
</style>
""",
    unsafe_allow_html=True,
)


def load_default_image() -> Image.Image:
    if DEFAULT_IMAGE.exists():
        return Image.open(DEFAULT_IMAGE)
    return Image.new("RGB", (1280, 720), color=(245, 247, 250))


def load_logo() -> str | None:
    if LOGO_IMAGE.exists():
        return str(LOGO_IMAGE)
    return None


def demo_metrics() -> dict[str, int]:
    return {
        "Active Workers": 18,
        "PPE Compliant": 14,
        "PPE Violations": 3,
        "Zone Intrusions": 1,
    }


def demo_alerts() -> list[dict[str, str]]:
    return [
        {
            "time": "10:43 AM",
            "type": "PPE",
            "detail": "Worker without helmet near Scaffold A.",
        },
        {
            "time": "10:39 AM",
            "type": "Zone",
            "detail": "Unauthorized entry in Hazard Zone 2.",
        },
        {
            "time": "10:32 AM",
            "type": "PPE",
            "detail": "No safety vest detected at Loading Bay.",
        },
    ]


def demo_timeline() -> np.ndarray:
    return np.array([3, 5, 4, 6, 2, 3, 1, 4, 3, 2, 4, 3])


if "running" not in st.session_state:
    st.session_state.running = False
if "alerts" not in st.session_state:
    st.session_state.alerts = []
if "frames_processed" not in st.session_state:
    st.session_state.frames_processed = 0


@st.cache_resource
def load_detector(model_path: str, conf: float) -> SafeSightDetector:
    return SafeSightDetector(model_path=model_path, conf_threshold=conf)


def draw_status_alerts(
    alert_box: st.delta_generator.DeltaGenerator, alerts: list[str]
) -> None:
    alert_box.empty()
    with alert_box.container():
        if not alerts:
            st.write("No active alerts.")
            return
        for alert in alerts[:10]:
            st.markdown(
                f"<span class='alert-pill'>{alert}</span>",
                unsafe_allow_html=True,
            )


with st.container():
    st.markdown("<div class='app-shell'>", unsafe_allow_html=True)

    st.markdown(
        """
        <div class="title-bar">
            <div>
                <h1>SafeSight Safety Command Center</h1>
                <div>Real-time PPE compliance and restricted-zone monitoring</div>
            </div>
            <div class="title-pill">LIVE MONITORING</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    with st.sidebar:
        logo = load_logo()
        if logo:
            st.image(logo, width=64)
        st.title("SafeSight")
        st.caption("Safety intelligence for industrial sites.")

        model_path = st.text_input("Model Path", "best.pt")
        confidence = st.slider("Detection confidence", 0.1, 0.9, 0.45, 0.05)

        st.divider()
        source_type = st.radio(
            "Video Source", ["Demo feed", "Upload video", "Webcam", "RTSP"], index=0
        )
        uploaded_file = None
        webcam_index = 0
        rtsp_url = ""

        if source_type == "Upload video":
            uploaded_file = st.file_uploader("Upload Video", type=["mp4", "avi", "mov"])
        elif source_type == "Webcam":
            webcam_index = st.number_input("Camera Index", 0, 5, 0)
        elif source_type == "RTSP":
            rtsp_url = st.text_input("RTSP URL")

        st.divider()
        use_manual_zone = st.checkbox("Manual Restricted Zone")
        zone_input = ""
        if use_manual_zone:
            zone_input = st.text_area(
                "Zone Points (x,y per line)",
                "100,200\n500,200\n500,450\n100,450",
            )

        st.divider()
        if st.button("▶ START"):
            st.session_state.running = True
            st.session_state.alerts = []
        if st.button("⏹ STOP"):
            st.session_state.running = False

        st.divider()
        st.caption("Last model refresh: 5 minutes ago")

    metrics = demo_metrics()

    st.markdown(
        f"""
        <div class="metric-grid">
            <div class="metric-card">
                <span>Active Workers</span>
                <strong>{metrics['Active Workers']}</strong>
            </div>
            <div class="metric-card">
                <span>PPE Compliant</span>
                <strong>{metrics['PPE Compliant']}</strong>
            </div>
            <div class="metric-card">
                <span>PPE Violations</span>
                <strong>{metrics['PPE Violations']}</strong>
            </div>
            <div class="metric-card">
                <span>Zone Intrusions</span>
                <strong>{metrics['Zone Intrusions']}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    left, right = st.columns([2.2, 1], gap="large")

    with left:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("Live Safety Feed")
        st.caption(f"Source: {source_type} · Confidence ≥ {confidence:.2f}")

        video_placeholder = st.empty()
        metrics_row = st.empty()

        st.markdown("</div>", unsafe_allow_html=True)

        st.write("")

        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("Violation Timeline (Last 12 Intervals)")
        st.line_chart(demo_timeline())
        st.caption("Trend of detected PPE and zone violations over time.")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("Active Alerts")
        alert_box = st.empty()
        st.markdown("</div>", unsafe_allow_html=True)

        st.write("")

        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("Zone Monitor")
        st.write("Zone 1: Scaffold Area — ✅ Clear")
        st.write("Zone 2: Heavy Machinery — ⚠️ Intrusion detected")
        st.write("Zone 3: Electrical Room — ✅ Clear")
        st.markdown("</div>", unsafe_allow_html=True)

        st.write("")

        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("PPE Compliance Breakdown")
        compliance = np.array([78, 12, 6, 4])
        st.bar_chart(compliance, height=220)
        st.caption("Helmet, Vest, Mask, Gloves (percentage).")
        st.markdown("</div>", unsafe_allow_html=True)

    if st.session_state.running:
        if not Path(model_path).exists():
            st.error("Model file not found.")
            st.stop()

        detector = load_detector(model_path, confidence)

        if use_manual_zone:
            try:
                pts = []
                for line in zone_input.strip().split("\n"):
                    x, y = map(int, line.split(","))
                    pts.append((x, y))
                detector.set_zone(pts)
            except ValueError:
                st.warning("Invalid zone input.")

        if source_type == "Upload video":
            if uploaded_file is None:
                st.warning("Upload a video first.")
                st.stop()
            tmp_file = tempfile.NamedTemporaryFile(delete=False)
            tmp_file.write(uploaded_file.getbuffer())
            tmp_path = tmp_file.name
            cap = cv2.VideoCapture(tmp_path)
        elif source_type == "Webcam":
            cap = cv2.VideoCapture(webcam_index)
        elif source_type == "RTSP":
            cap = cv2.VideoCapture(rtsp_url)
        else:
            cap = None

        if cap is None:
            video_placeholder.image(load_default_image(), use_column_width=True)
            alert_box.warning(
                "Demo feed enabled. Start a real source for live detection."
            )
        else:
            if not cap.isOpened():
                st.error("Cannot open video source.")
                st.stop()

            while st.session_state.running:
                ret, frame = cap.read()
                if not ret:
                    break

                result = detector.process_frame(frame)
                st.session_state.frames_processed += 1

                rgb = cv2.cvtColor(result.frame, cv2.COLOR_BGR2RGB)
                video_placeholder.image(rgb, channels="RGB", use_column_width=True)

                metrics_row.empty()
                with metrics_row.container():
                    cols = st.columns(5)
                    cols[0].metric("Workers", result.total_workers)
                    cols[1].metric("Violations", result.violation_count)
                    cols[2].metric("Safe Workers", result.safe_count)
                    cols[3].metric("FPS", f"{result.fps:.1f}")
                    cols[4].metric("Frames", st.session_state.frames_processed)

                st.session_state.alerts.extend(result.alerts)
                st.session_state.alerts = (
                    list(reversed(result.alerts)) + st.session_state.alerts
                )[:10]
                draw_status_alerts(alert_box, st.session_state.alerts)

                time.sleep(0.01)

            cap.release()
            st.session_state.running = False
            st.success("Monitoring stopped.")
    else:
        video_placeholder.image(load_default_image(), use_column_width=True)
        draw_status_alerts(
            alert_box,
            [a["detail"] for a in demo_alerts()][::-1][:10],
        )

    st.write("")
    now = datetime.now().strftime("%b %d, %Y · %I:%M %p")
    st.markdown(
        f"<div class='footer-note'>Dashboard refreshed: {now}</div>",
        unsafe_allow_html=True,
    )

    st.markdown("</div>", unsafe_allow_html=True)
