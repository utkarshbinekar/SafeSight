from __future__ import annotations

from datetime import datetime
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
from dotenv import load_dotenv

from alerts import ZoneIntrusionAlerter
from tracked_detector import TrackedSafeSightDetector

# ─────────────────────────────────────────
# Boot — load .env then build alerter once
# ─────────────────────────────────────────

load_dotenv()

try:
    alerter          = ZoneIntrusionAlerter.from_env()
    _alerter_ready   = True
    _alerter_missing = ""
except EnvironmentError as _env_err:
    alerter          = None
    _alerter_ready   = False
    _alerter_missing = str(_env_err)

ASSETS_DIR      = Path(__file__).resolve().parent / "assets" / "images"
DEFAULT_IMAGE   = ASSETS_DIR / "test_results.png"
LOGO_IMAGE      = ASSETS_DIR / "logo.svg"
PAGE_ICON_IMAGE = ASSETS_DIR / "page_icon.png"


# ─────────────────────────────────────────
# Page Icon
# ─────────────────────────────────────────

def load_page_icon() -> Image.Image | str:
    if not PAGE_ICON_IMAGE.exists():
        return "🛡️"
    icon      = Image.open(PAGE_ICON_IMAGE).convert("RGBA")
    contained = ImageOps.contain(icon, (192, 192), method=Image.Resampling.LANCZOS)
    canvas    = Image.new("RGBA", (256, 256), (11, 18, 32, 255))
    offset    = (
        (canvas.width  - contained.width)  // 2,
        (canvas.height - contained.height) // 2,
    )
    canvas.paste(contained, offset, contained)
    return canvas


st.set_page_config(
    page_title="SafeSight — PPE Monitor",
    page_icon=load_page_icon(),
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --bg-main: #08111f;
    --bg-card: rgba(13,22,38,0.92);
    --bg-card-strong: #0f1b31;
    --border: rgba(148,163,184,0.14);
    --border-strong: rgba(125,211,252,0.24);
    --text-main: #e5eefc;
    --text-muted: #93a4bd;
    --text-soft: #6f829d;
    --danger-bg: rgba(127,29,29,0.32);
    --danger-text: #fecaca;
}

html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; color: var(--text-main); }

body, .stApp {
    background:
        radial-gradient(900px 520px at 12% 10%, rgba(31,93,155,0.28) 0%, rgba(8,17,31,0) 60%),
        radial-gradient(760px 460px at 88% 2%,  rgba(21,128,61,0.16) 0%, rgba(8,17,31,0) 58%),
        linear-gradient(180deg, #050a14 0%, var(--bg-main) 55%, #050a14 100%);
}

[data-testid="stAppViewContainer"] > .main { background: transparent; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(5,10,20,0.98) 0%, rgba(12,22,40,0.96) 100%);
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text-main); }

.block-container { max-width: 100%; padding: 1rem 1.5rem 2rem 1.5rem; }
.app-shell { padding: 0.5rem 0 2rem 0; }

.title-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: 1.25rem 1.5rem;
    border-radius: 20px;
    background: linear-gradient(120deg, rgba(11,18,32,0.98) 0%, rgba(17,34,58,0.96) 58%, rgba(10,18,33,0.98) 100%);
    box-shadow: 0 20px 54px rgba(0,0,0,0.32);
    border: 1px solid var(--border-strong);
}
.title-bar h1 { font-size: 1.8rem; margin: 0; }

.title-pill {
    background: rgba(76,201,240,0.14);
    padding: 0.35rem 0.75rem;
    border-radius: 999px;
    font-size: 0.85rem;
    color: #d9f6ff;
    border: 1px solid rgba(76,201,240,0.24);
}

.voice-pill-on {
    display: inline-block;
    background: rgba(34,197,94,0.15);
    color: #86efac;
    border: 1px solid rgba(34,197,94,0.3);
    border-radius: 999px;
    padding: 0.28rem 0.75rem;
    font-size: 0.8rem;
    font-weight: 600;
}
.voice-pill-off {
    display: inline-block;
    background: rgba(148,163,184,0.1);
    color: var(--text-muted);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 0.28rem 0.75rem;
    font-size: 0.8rem;
    font-weight: 600;
}
.voice-speaking {
    display: inline-block;
    background: rgba(251,191,36,0.15);
    color: #fde68a;
    border: 1px solid rgba(251,191,36,0.3);
    border-radius: 999px;
    padding: 0.28rem 0.75rem;
    font-size: 0.8rem;
    font-weight: 600;
    animation: pulse 1s ease-in-out infinite;
}
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.55} }

.metric-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0,1fr));
    gap: 1rem;
}
.metric-card {
    background: linear-gradient(180deg, rgba(15,27,49,0.98) 0%, rgba(9,17,31,0.98) 100%);
    color: var(--text-main);
    border-radius: 16px;
    padding: 1rem 1.25rem;
    border: 1px solid var(--border);
    box-shadow: 0 12px 28px rgba(0,0,0,0.22);
}
.metric-card span   { display: block; font-size: 0.85rem; color: var(--text-muted); }
.metric-card strong { font-size: 1.7rem; }

.alert-pill {
    display: block;
    width: 100%;
    box-sizing: border-box;
    background: var(--danger-bg);
    color: var(--danger-text);
    padding: 0.55rem 0.8rem;
    border-radius: 12px;
    font-size: 0.85rem;
    font-weight: 600;
    border: 1px solid rgba(248,113,113,0.18);
    margin-bottom: 0.6rem;
}

/* Zone alert — brighter red highlight */
.zone-alert-pill {
    display: block;
    width: 100%;
    box-sizing: border-box;
    background: rgba(239,68,68,0.2);
    color: #fca5a5;
    padding: 0.6rem 0.9rem;
    border-radius: 12px;
    font-size: 0.88rem;
    font-weight: 700;
    border: 1px solid rgba(239,68,68,0.4);
    margin-bottom: 0.6rem;
    letter-spacing: 0.02em;
}

.footer-note { color: var(--text-soft); font-size: 0.85rem; }

.sidebar-brand {
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    padding: 0.25rem 0 0.75rem 0;
}
.sidebar-brand img {
    width: min(78%, 180px);
    max-width: 180px;
    margin: 0 auto 0.5rem;
    display: block;
    filter: drop-shadow(0 18px 34px rgba(0,0,0,0.34));
}
.sidebar-brand-title { font-size: 1.35rem; font-weight: 700; color: var(--text-main); }
.sidebar-brand-copy  { color: var(--text-muted); font-size: 0.9rem; }

.empty-feed {
    min-height: 360px;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    border-radius: 16px;
    border: 1px dashed rgba(148,163,184,0.24);
    background: linear-gradient(180deg, rgba(13,22,38,0.92), rgba(10,18,32,0.96));
    color: var(--text-muted);
    padding: 1.5rem;
}

[data-testid="stImage"] img   { border-radius: 16px; }
[data-testid="stMetric"]      { background: var(--bg-card-strong); border: 1px solid var(--border); border-radius: 14px; padding: 0.85rem 1rem; }
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] { color: var(--text-main); }

[data-baseweb="radio"] label,
[data-baseweb="checkbox"] label,
.stSelectbox label, .stTextInput label,
.stTextArea label, .stSlider label,
.stFileUploader label, .stNumberInput label { color: var(--text-main); }

.stCaption, .stMarkdown p { color: var(--text-muted); }

.stTextInput input, .stTextArea textarea, .stNumberInput input {
    background: rgba(9,17,31,0.92);
    color: var(--text-main);
    border: 1px solid var(--border);
}

.stButton button {
    width: 100%;
    background: linear-gradient(180deg, #16314e 0%, #10243b 100%);
    color: var(--text-main);
    border: 1px solid var(--border-strong);
}
.stButton button:hover { border-color: rgba(76,201,240,0.38); color: #ffffff; }

@media (max-width: 1200px) { .metric-grid { grid-template-columns: repeat(2,minmax(0,1fr)); } }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────

def load_default_image() -> Image.Image:
    if DEFAULT_IMAGE.exists():
        return Image.open(DEFAULT_IMAGE)
    return Image.new("RGB", (1280, 720), color=(245, 247, 250))


def load_logo() -> str | None:
    return str(LOGO_IMAGE) if LOGO_IMAGE.exists() else None


def demo_metrics() -> dict:
    return {"Active Workers": 18, "PPE Compliant": 14, "PPE Violations": 3, "Zone Intrusions": 1}


def demo_alerts() -> list:
    return [
        {"detail": "Worker without helmet near Scaffold A."},
        {"detail": "Unauthorized entry in Hazard Zone 2."},
        {"detail": "No safety vest detected at Loading Bay."},
    ]


def demo_timeline() -> np.ndarray:
    return np.array([3, 5, 4, 6, 2, 3, 1, 4, 3, 2, 4, 3])


if "running" not in st.session_state:
    st.session_state.running = False
if "alerts" not in st.session_state:
    st.session_state.alerts = []
if "frames_processed" not in st.session_state:
    st.session_state.frames_processed = 0
if "session_epoch" not in st.session_state:
    st.session_state.session_epoch = None

for key, default in [
    ("running",            False),
    ("alerts",             []),
    ("frames_processed",   0),
    ("voice_enabled",      True),
    ("alert_email_count",  0),
    ("alert_last_sent",    None),
    ("alert_last_error",   None),
    ("alerts_enabled",     True),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ─────────────────────────────────────────
# Detector Loader (cached)
# ─────────────────────────────────────────

@st.cache_resource
def load_detector(
    model_path: str,
    conf: float,
    source_type: str,
    session_epoch: int,
) -> TrackedSafeSightDetector:
    return TrackedSafeSightDetector(
        model_path=model_path,
        conf_threshold=conf,
        source_type=source_type,
        session_epoch=session_epoch,
        enable_voice=True,
    )


# ─────────────────────────────────────────
# Alert Renderer
# ─────────────────────────────────────────

def draw_status_alerts(alert_box, alerts: list[str]) -> None:
    alert_box.empty()
    with alert_box.container():
        if not alerts:
            st.write("No active alerts.")
            return
        for alert in alerts[:10]:
            # Zone intrusion alerts get the brighter red pill
            pill_class = "zone-alert-pill" if "ZONE" in alert.upper() else "alert-pill"
            st.markdown(
                f"<span class='{pill_class}'>{alert}</span>",
                unsafe_allow_html=True,
            )


# ─────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────

with st.sidebar:
    logo = load_logo()
    st.markdown("<div class='sidebar-brand'>", unsafe_allow_html=True)
    if logo:
        st.image(logo, use_column_width=True)
    st.markdown("""
        <div class="sidebar-brand-title">SafeSight</div>
        <div class="sidebar-brand-copy">Safety intelligence for industrial sites.</div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    model_path = st.text_input("Model Path", "best.pt")
    confidence = st.slider("Detection confidence", 0.1, 0.9, 0.45, 0.05)

    st.divider()

    source_type   = st.radio("Video Source", ["Demo feed", "Upload video", "Webcam", "RTSP"], index=0)
    uploaded_file = None
    webcam_index  = 0
    rtsp_url      = ""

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

    # ── Zone Voice Alert ─────────────────────────────────────────────────────
    st.divider()
    st.markdown("#### 🔊 Zone Voice Alert")
    st.caption("Voice speaks only when a worker enters the restricted zone.")

    voice_toggle = st.toggle(
        "Enable zone voice alert",
        value = st.session_state.voice_enabled,
        key   = "voice_toggle_widget",
    )

    # Apply toggle instantly to the cached detector — no restart needed
    if voice_toggle != st.session_state.voice_enabled:
        st.session_state.voice_enabled = voice_toggle
        try:
            if st.session_state.session_epoch is not None:
                active_detector = load_detector(
                    model_path,
                    confidence,
                    source_type,
                    st.session_state.session_epoch,
                )
            else:
                active_detector = None
            if active_detector and active_detector.voice:
                if voice_toggle:
                    active_detector.voice.enable()
                else:
                    active_detector.voice.disable()
        except Exception:
            pass

    zone_repeat_interval = 10
    if voice_toggle:
        zone_repeat_interval = st.slider(
            "Repeat alert every X seconds",
            min_value = 3,
            max_value = 60,
            value     = 10,
            step      = 1,
            help      = "How often the zone alert repeats while someone is still in the zone",
        )
        st.caption(f"⏱️ Alert will repeat every **{zone_repeat_interval}s** while zone is occupied.")

    st.divider()

    col1, col2 = st.columns(2)
    if col1.button("▶ START"):
        st.session_state.running          = True
        st.session_state.alerts           = []
        st.session_state.frames_processed = 0
        st.session_state.session_epoch    = int(time.time())
        load_detector.clear()
    if col2.button("⏹ STOP"):
        st.session_state.running = False

    # ── Email Alert Status ───────────────────────────────────────────────────
    st.divider()
    st.markdown("#### 📬 Email Alert Status")

    st.session_state.alerts_enabled = st.checkbox(
        "Enable email alerts",
        value=st.session_state.alerts_enabled,
        help="Uncheck to pause zone intrusion emails without resetting count or cooldown.",
    )

    if not _alerter_ready:
        st.warning(f"Alerts disabled: {_alerter_missing}", icon="⚙️")
    else:
        total         = st.session_state.alert_email_count
        last          = st.session_state.alert_last_sent
        err           = st.session_state.alert_last_error
        cooldown_left = alerter.cooldown_remaining if st.session_state.running else 0.0

        if not st.session_state.alerts_enabled:
            st.caption("⏸ Alerts are paused.")
        elif err:
            st.error(f"**Send failed:** {err}", icon="🚨")
        elif total == 0:
            st.info("No alerts sent yet.", icon="📭")
        else:
            st.success(f"Last sent at **{last}**", icon="✅")

        col_a, col_b = st.columns(2)
        col_a.metric("Emails sent", total)
        col_b.metric("Cooldown", f"{cooldown_left:.0f}s" if cooldown_left > 0 else "Ready ✓")

        btn1, btn2 = st.columns(2)
        with btn1:
            if st.button("🔄 Reset cooldown"):
                alerter.reset_cooldown()
                st.toast("Cooldown cleared — next intrusion sends immediately.")
        with btn2:
            if st.button("🧪 Send test"):
                try:
                    alerter.reset_cooldown()

                    class _FakeResult:
                        zone_intrusion_count = 1

                    sent = alerter.notify_if_needed(_FakeResult())
                    if sent:
                        st.session_state.alert_email_count += 1
                        st.session_state.alert_last_sent   = time.strftime("%H:%M:%S")
                        st.session_state.alert_last_error  = None
                        st.toast("✅ Test email sent!")
                    else:
                        st.toast("⚠️ Returned False — check .env credentials.")
                except Exception as exc:
                    st.session_state.alert_last_error = str(exc)
                    st.toast(f"❌ {exc}")
    # ────────────────────────────────────────────────────────────────────────

    st.divider()
    st.caption("Last model refresh: 5 minutes ago")


# ─────────────────────────────────────────
# Page Shell
# ─────────────────────────────────────────

with st.container():
    st.markdown("<div class='app-shell'>", unsafe_allow_html=True)

    voice_pill_html = (
        "<span class='voice-pill-on'>🔊 Zone Alert ON</span>"
        if st.session_state.voice_enabled
        else "<span class='voice-pill-off'>🔇 Zone Alert OFF</span>"
    )

    st.markdown(f"""
        <div class="title-bar">
            <div>
                <h1>SafeSight Safety Command Center</h1>
                <div>Real-time PPE compliance and restricted-zone monitoring</div>
            </div>
            <div style="display:flex;gap:0.6rem;align-items:center;">
                {voice_pill_html}
                <div class="title-pill">LIVE MONITORING</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.write("")

    metrics = demo_metrics()
    st.markdown(f"""
        <div class="metric-grid">
            <div class="metric-card"><span>Active Workers</span><strong>{metrics['Active Workers']}</strong></div>
            <div class="metric-card"><span>PPE Compliant</span><strong>{metrics['PPE Compliant']}</strong></div>
            <div class="metric-card"><span>PPE Violations</span><strong>{metrics['PPE Violations']}</strong></div>
            <div class="metric-card"><span>Zone Intrusions</span><strong>{metrics['Zone Intrusions']}</strong></div>
        </div>
    """, unsafe_allow_html=True)

    st.write("")

    left, right = st.columns([2.2, 1], gap="large")

    with left:
        st.subheader("Live Safety Feed")
        st.caption(f"Source: {source_type} · Confidence ≥ {confidence:.2f}")
        video_placeholder = st.empty()
        metrics_row       = st.empty()
        st.write("")
        st.subheader("Violation Timeline (Last 12 Intervals)")
        st.line_chart(demo_timeline())
        st.caption("Trend of detected PPE and zone violations over time.")

    with right:
        st.subheader("Active Alerts")
        alert_box = st.empty()

        st.write("")
        st.subheader("🔊 Zone Voice Status")
        voice_status_box = st.empty()

        # Initial status display
        if st.session_state.voice_enabled:
            voice_status_box.markdown(
                "<span class='voice-pill-on'>🔊 Ready — monitoring zone</span>",
                unsafe_allow_html=True,
            )
        else:
            voice_status_box.markdown(
                "<span class='voice-pill-off'>🔇 Zone voice disabled</span>",
                unsafe_allow_html=True,
            )

        st.write("")
        st.subheader("Zone Monitor")
        st.write("Zone 1: Scaffold Area — ✅ Clear")
        st.write("Zone 2: Heavy Machinery — ⚠️ Intrusion detected")
        st.write("Zone 3: Electrical Room — ✅ Clear")

        st.write("")
        st.subheader("PPE Compliance Breakdown")
        st.bar_chart(np.array([78, 12, 6, 4]), height=220)
        st.caption("Helmet, Vest, Mask, Gloves (percentage).")


    # ─────────────────────────────────────────
    # Live Detection Loop
    # ─────────────────────────────────────────

    if st.session_state.running:

        if not Path(model_path).exists():
            st.error("Model file not found.")
            st.stop()

        detector = load_detector(
            model_path,
            confidence,
            source_type,
            st.session_state.session_epoch,
        )

        # Apply live voice state + repeat interval to detector (no restart needed)
        if detector.voice:
            detector.voice_enabled = st.session_state.voice_enabled
            detector.voice.set_repeat_interval(zone_repeat_interval)
            if st.session_state.voice_enabled:
                detector.voice.enable()
            else:
                detector.voice.disable()

        # Apply restricted zone polygon
        if use_manual_zone:
            try:
                pts = []
                for line in zone_input.strip().split("\n"):
                    x, y = map(int, line.split(","))
                    pts.append((x, y))
                detector.set_zone(pts)
            except Exception:
                st.warning("Invalid zone input — check format (x,y per line).")
        else:
            detector.zone_polygon = None

        # Open the selected video source
        if source_type == "Upload video":
            if uploaded_file is None:
                st.warning("Upload a video first.")
                st.stop()
            tmp = tempfile.NamedTemporaryFile(delete=False)
            tmp.write(uploaded_file.getbuffer())
            cap = cv2.VideoCapture(tmp.name)
        elif source_type == "Webcam":
            cap = cv2.VideoCapture(webcam_index)
        elif source_type == "RTSP":
            cap = cv2.VideoCapture(rtsp_url)
        else:
            cap = None

        if cap is None:
            # Demo feed — show static image
            video_placeholder.image(load_default_image(), use_column_width=True)
            alert_box.warning("Demo feed active. Start a real source for live detection.")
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

                # ── Zone intrusion email ───────────────────────────────────
                if _alerter_ready and st.session_state.alerts_enabled:
                    try:
                        sent = alerter.notify_if_needed(result)
                        if sent:
                            st.session_state.alert_email_count += 1
                            st.session_state.alert_last_sent   = time.strftime("%H:%M:%S")
                            st.session_state.alert_last_error  = None
                    except Exception as exc:
                        st.session_state.alert_last_error = str(exc)
                # ──────────────────────────────────────────────────────────

                rgb = cv2.cvtColor(result.frame, cv2.COLOR_BGR2RGB)
                video_placeholder.image(rgb, channels="RGB", use_column_width=True)

                metrics_row.empty()
                with metrics_row.container():
                    cols = st.columns(5)
                    cols[0].metric("Workers",    result.total_workers)
                    cols[1].metric("Violations", result.violation_count)
                    cols[2].metric("Safe",       result.safe_count)
                    cols[3].metric("FPS",        f"{result.fps:.1f}")
                    cols[4].metric("Frames",     st.session_state.frames_processed)

                st.session_state.alerts = (
                    list(reversed(result.alerts)) + st.session_state.alerts
                )[:10]
                draw_status_alerts(alert_box, st.session_state.alerts)

                # ── Voice status panel ────────────────────────────────────
                if st.session_state.voice_enabled and detector.voice:
                    if detector.voice.speaking:
                        voice_status_box.markdown(
                            "<span class='voice-speaking'>🔊 Speaking — Zone Intrusion!</span>",
                            unsafe_allow_html=True,
                        )
                    elif result.zone_intrusion_count > 0:
                        elapsed = time.time() - detector.voice.last_spoken
                        wait    = max(0, int(zone_repeat_interval - elapsed))
                        voice_status_box.markdown(
                            f"<span class='voice-pill-on'>⚠️ Zone occupied · next alert in {wait}s</span>",
                            unsafe_allow_html=True,
                        )
                    else:
                        voice_status_box.markdown(
                            "<span class='voice-pill-on'>🔊 Ready — monitoring zone</span>",
                            unsafe_allow_html=True,
                        )
                else:
                    voice_status_box.markdown(
                        "<span class='voice-pill-off'>🔇 Zone voice disabled</span>",
                        unsafe_allow_html=True,
                    )

                time.sleep(0.01)

            cap.release()
            st.session_state.running = False
            st.success("Monitoring stopped.")

    else:
        if source_type == "Demo feed":
            video_placeholder.image(load_default_image(), use_column_width=True)
            draw_status_alerts(alert_box, [a["detail"] for a in demo_alerts()])
        else:
            video_placeholder.markdown(
                "<div class='empty-feed'>Start monitoring to display the live safety stream.</div>",
                unsafe_allow_html=True,
            )
            draw_status_alerts(alert_box, [])

    st.write("")
    now = datetime.now().strftime("%b %d, %Y · %I:%M %p")
    st.markdown(f"<div class='footer-note'>Dashboard refreshed: {now}</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
