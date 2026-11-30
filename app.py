import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
import av, cv2, numpy as np, pandas as pd, threading, time, os
from ultralytics import YOLO
from datetime import datetime
from collections import deque

st.set_page_config(page_title="AI-Powered Intelligent Video Analytics", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

/* Hide default Streamlit chrome (top bar, menu, toolbar, footer) */
#MainMenu { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent !important; }[data-testid="stToolbar"] { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }
footer { visibility: hidden; }

/* Base Application Surface & Typography - Scandinavian Sage & Warm Linen */
html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    background-color: #F7F6F2;
    color: #23332C;
}

.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 2.25rem !important;
    padding-right: 2.25rem !important;
    max-width: 1480px;
}

/* Sidebar Control Room Styling - Warm Sand */
section[data-testid="stSidebar"] {
    background-color: #EFECE6;
    border-right: 1px solid #E4E0D8;
    box-shadow: 2px 0 14px rgba(35, 51, 44, 0.04);
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1.5rem !important;
    padding-left: 1.25rem !important;
    padding-right: 1.25rem !important;
}

section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #23332C;
    font-weight: 700;
    font-size: 1.05rem;
    letter-spacing: -0.01em;
}

section[data-testid="stSidebar"] label {
    color: #23332C !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
}

/* Primary Buttons - Calm Botanical Sage */
.stButton > button,
section[data-testid="stSidebar"] .stButton > button {
    width: 100%;
    background-color: #2C4A3E;
    color: #FFFFFF;
    border: 1px solid #2C4A3E;
    border-radius: 10px;
    font-weight: 600;
    font-size: 0.85rem;
    padding: 0.55rem 1rem;
    transition: all 0.2s ease;
    box-shadow: 0 2px 6px rgba(44, 74, 62, 0.14);
}

.stButton > button:hover,
section[data-testid="stSidebar"] .stButton > button:hover {
    background-color: #3E6656;
    border-color: #3E6656;
    color: #FFFFFF;
    box-shadow: 0 4px 12px rgba(44, 74, 62, 0.2);
}

.stButton > button:focus,
section[data-testid="stSidebar"] .stButton > button:focus {
    outline: none;
    box-shadow: 0 0 0 3px rgba(62, 102, 86, 0.25);
}

/* Sidebar Brand Card & Legend */
.sidebar-brand {
    background: #FFFFFF;
    border: 1px solid #E4E0D8;
    border-left: 4px solid #2C4A3E;
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 18px;
    box-shadow: 0 2px 8px rgba(35, 51, 44, 0.04);
}

.sidebar-brand-eyebrow {
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #5C6B63;
}

.sidebar-brand-title {
    font-size: 14px;
    font-weight: 700;
    color: #23332C;
    margin-top: 2px;
}

.sidebar-legend {
    background: #FFFFFF;
    border: 1px solid #E4E0D8;
    border-radius: 12px;
    padding: 14px;
    margin-top: 18px;
    box-shadow: 0 2px 8px rgba(35, 51, 44, 0.04);
}

.legend-heading {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #5C6B63;
    margin-bottom: 10px;
}

.legend-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    font-weight: 600;
    color: #23332C;
    padding: 5px 0;
}

.legend-dot {
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    margin-right: 8px;
}

/* Top Header Banner - Calm Deep Botanical Sage */
.header-box {
    background: linear-gradient(135deg, #2C4A3E 0%, #3E6656 100%);
    color: #FFFFFF;
    padding: 22px 28px;
    border-radius: 16px;
    margin-bottom: 22px;
    border: 1px solid rgba(255, 255, 255, 0.12);
    box-shadow: 0 10px 24px -6px rgba(44, 74, 62, 0.22), 0 4px 10px -2px rgba(35, 51, 44, 0.08);
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 16px;
}

.header-eyebrow {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #D6E6DF;
    margin-bottom: 5px;
}

.header-title {
    margin: 0;
    color: #FFFFFF;
    font-size: 24px;
    font-weight: 800;
    letter-spacing: -0.02em;
    line-height: 1.2;
}

.header-subtitle {
    margin: 6px 0 0 0;
    color: #D6E6DF;
    font-size: 13px;
    font-weight: 500;
}

.header-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(214, 230, 223, 0.28);
    backdrop-filter: blur(8px);
    padding: 8px 14px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    color: #F7F6F2;
    letter-spacing: 0.03em;
}

.pulse-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: #9ED4B8;
    box-shadow: 0 0 0 3px rgba(158, 212, 184, 0.28);
}

/* Section Headers & Panel Cards */
.section-bar {
    background: #FFFFFF;
    border: 1px solid #E4E0D8;
    border-radius: 12px;
    padding: 12px 18px;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: 0 2px 8px rgba(35, 51, 44, 0.04);
}

.section-bar-title {
    font-size: 14px;
    font-weight: 700;
    color: #23332C;
    letter-spacing: -0.01em;
    margin: 0;
}

.section-bar-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    color: #4A6B7C;
    background: #F7F6F2;
    padding: 4px 10px;
    border-radius: 999px;
    border: 1px solid #E4E0D8;
}

.panel-header {
    background: #FFFFFF;
    border: 1px solid #E4E0D8;
    border-bottom: 3px solid #2C4A3E;
    border-radius: 12px 12px 10px 10px;
    padding: 11px 16px;
    margin-bottom: 10px;
    box-shadow: 0 2px 8px rgba(35, 51, 44, 0.04);
}

.panel-title {
    font-size: 13.5px;
    font-weight: 700;
    color: #23332C;
    margin: 0;
}

.panel-sub {
    font-size: 11.5px;
    color: #5C6B63;
    margin-top: 2px;
    font-weight: 500;
}

/* KPI Telemetry Cards */
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E4E0D8;
    border-radius: 14px;
    padding: 16px 20px;
    box-shadow: 0 2px 10px rgba(35, 51, 44, 0.04);
    margin-bottom: 16px;
    transition: transform 0.18s ease, box-shadow 0.18s ease;
}

.kpi-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(35, 51, 44, 0.08);
}

.kpi-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 8px;
}

.kpi-title {
    font-size: 11px;
    font-weight: 700;
    color: #5C6B63;
    text-transform: uppercase;
    letter-spacing: 0.07em;
}

.kpi-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.kpi-value {
    font-family: 'Inter', sans-serif;
    font-variant-numeric: tabular-nums;
    font-size: 26px;
    font-weight: 800;
    color: #23332C;
    line-height: 1.15;
    letter-spacing: -0.02em;
}

.kpi-foot {
    font-size: 11.5px;
    color: #6B7A72;
    font-weight: 500;
    margin-top: 6px;
}

/* Media, Alerts & DataFrame Surfaces */
[data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid #E4E0D8;
    box-shadow: 0 4px 12px rgba(35, 51, 44, 0.06);
}

[data-testid="stDataFrame"] {
    background: #FFFFFF;
    border-radius: 12px;
    border: 1px solid #E4E0D8;
    padding: 4px;
    box-shadow: 0 4px 12px rgba(35, 51, 44, 0.04);
}

div[data-testid="stAlert"] {
    background-color: #FFFFFF;
    border: 1px solid #E4E0D8;
    border-left: 4px solid #2C4A3E;
    border-radius: 12px;
    color: #23332C;
    box-shadow: 0 2px 6px rgba(35, 51, 44, 0.04);
}

hr {
    margin: 1.25rem 0 1.4rem 0;
    border: none;
    border-top: 1px solid #E4E0D8;
}
</style>
""", unsafe_allow_html=True)

os.makedirs("alerts", exist_ok=True)

@st.cache_resource
def load_yolo():
    return YOLO("yolov8n.pt")

model = load_yolo()

@st.cache_resource
def get_state():
    return {"lock": threading.Lock(), "fps": 0.0, "people": 0, "alerts": 0, "status": "NORMAL", "snap": None, "enhanced": None, "logs": list(), "last_save": 0.0}

state = get_state()

st.markdown("""
<div class="header-box">
<div>
<div class="header-eyebrow">University Security Operations Center &bull; Real-Time Edge Analytics</div>
<h2 class="header-title">AI-Powered Intelligent Video Analytics Platform</h2>
<p class="header-subtitle">Campus Surveillance Control Room &nbsp;|&nbsp; Detect &bull; Track &bull; Alert &nbsp;|&nbsp; Monitor &bull; Analyze &bull; Protect</p>
</div>
<div class="header-badge">
<span class="pulse-dot"></span>
<span>CONTROL ROOM ACTIVE</span>
</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("""
<div class="sidebar-brand">
<div class="sidebar-brand-eyebrow">Security Console</div>
<div class="sidebar-brand-title">Detection &amp; Zone Parameters</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.header("Campus Surveillance Controls")
zone_start = st.sidebar.slider("Restricted Area Boundary (%)", 15, 80, 50, 5)
crowd_limit = st.sidebar.slider("Crowd Alert Threshold", 1, 15, 2, 1)
conf_thresh = st.sidebar.slider("AI Confidence Threshold", 0.20, 0.85, 0.35, 0.05)
night_mode = st.sidebar.checkbox("Low-Light Boost (CLAHE)", value=False)
show_trails = st.sidebar.checkbox("Show Motion Trails", value=True)
if st.sidebar.button("Clear Incident Logs"):
    with state.get("lock"):
        state.update({"alerts": 0, "logs": list(), "snap": None, "status": "NORMAL"})
    st.rerun()

st.sidebar.markdown("""
<div class="sidebar-legend">
<div class="legend-heading">Zone Threat Classification</div>
<div class="legend-row"><span><span class="legend-dot" style="background:#3D7A5E;"></span>NORMAL</span><span style="color:#3D7A5E; font-size:11px;">CLEAR</span></div>
<div class="legend-row"><span><span class="legend-dot" style="background:#C87D32;"></span>CROWD</span><span style="color:#C87D32; font-size:11px;">DENSITY</span></div>
<div class="legend-row"><span><span class="legend-dot" style="background:#B84A4A;"></span>ALERT</span><span style="color:#B84A4A; font-size:11px;">BREACH</span></div>
</div>
""", unsafe_allow_html=True)

def apply_low_light(frame):
    l, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
    cl = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)

class CampusProcessor(VideoProcessorBase):
    def __init__(self):
        self.history, self.prev_t = dict(), time.time()
        self.zone_pct, self.crowd_max, self.conf, self.night, self.trails = 50, 2, 0.35, False, True

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = cv2.resize(cv2.flip(frame.to_ndarray(format="bgr24"), 1), (860, 460))
        enhanced = apply_low_light(img)
        if self.night:
            img = enhanced.copy()
        h, w, _ = img.shape
        x_left = int(w * (self.zone_pct / 100.0))
        poly = np.array(((x_left, int(h * 0.06)), (int(w * 0.98), int(h * 0.06)), (int(w * 0.98), int(h * 0.95)), (x_left, int(h * 0.95))), np.int32)

        results = model.track(img, classes=list((0, 2, 3, 5, 67)), conf=self.conf, persist=True, verbose=False)
        intrusion, people = False, 0
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_id = int(box.cls.item())
                if cls_id == 0:
                    people += 1
                x1, y1, x2, y2 = map(int, box.xyxy.tolist().pop(0))
                lbl, cf = model.names.get(cls_id, "target"), float(box.conf.item())
                tid = int(box.id.item()) if box.id is not None else 0
                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                if tid not in self.history:
                    self.history.update({tid: deque(maxlen=25)})
                dq = self.history.get(tid)
                dq.append((cx, cy))

                in_z = (x2 > x_left + 15) or (cv2.pointPolygonTest(poly, (cx, cy), False) >= 0)
                intrusion = intrusion or in_z
                col = (40, 40, 220) if in_z else (46, 139, 87)
                tag = f"ALERT #{tid} | UNAUTHORIZED ({cf:.2f})" if in_z else f"NORMAL #{tid} | {lbl.upper()} ({cf:.2f})"
                cv2.rectangle(img, (x1, y1), (x2, y2), col, 3)
                cv2.rectangle(img, (x1, max(0, y1 - 24)), (x1 + len(tag) * 9, y1), col, -1)
                cv2.putText(img, tag, (x1 + 4, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)
                if self.trails and len(dq) > 1:
                    cv2.polylines(img, list((np.array(list(dq), np.int32).reshape((-1, 1, 2)),)), False, (245, 158, 11), 2)

        status = "ALERT" if intrusion else ("CROWD" if people >= self.crowd_max else "NORMAL")
        ov = img.copy()
        z_col = (40, 40, 220) if intrusion else (217, 119, 6)
        cv2.fillPoly(ov, list((poly,)), z_col)
        cv2.addWeighted(ov, 0.16, img, 0.84, 0, img)
        cv2.polylines(img, list((poly,)), True, z_col, 3)
        cv2.putText(img, "RESTRICTED CAMPUS ZONE", (x_left + 12, int(h * 0.13)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, z_col, 2)

        p_col = (40, 40, 220) if status == "ALERT" else ((11, 158, 245) if status == "CROWD" else (46, 139, 87))
        cv2.rectangle(img, (14, 14), (295, 50), p_col, -1)
        cv2.putText(img, f"STATUS: {status} | COUNT: {people}", (22, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        now = time.time()
        fps = 1.0 / max(now - self.prev_t, 1e-5)
        self.prev_t = now
        with state.get("lock"):
            state.update({"fps": fps, "people": people, "status": status, "enhanced": cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)})
            if (intrusion or people >= self.crowd_max) and (now - state.get("last_save") > 2.0):
                ts = datetime.now().strftime("%H:%M:%S")
                sp = f"alerts/campus_{ts.replace(':', '-')}.jpg"
                cv2.imwrite(sp, img)
                state.get("logs").insert(0, {"Time": ts, "Zone": "Campus Gate", "Event": status, "Count": people})
                state.update({"alerts": state.get("alerts") + 1, "last_save": now, "snap": sp})
        return av.VideoFrame.from_ndarray(img, format="bgr24")

@st.fragment(run_every=1.5)
def render_live_telemetry():
    with state.get("lock"):
        cur_fps, cur_people, cur_alerts, cur_st = state.get("fps"), state.get("people"), state.get("alerts"), state.get("status")
        enh_img, snap_path = state.get("enhanced"), state.get("snap")
        log_data = list(state.get("logs"))

    if cur_st == "ALERT":
        st_col = "#B84A4A"
        st_bg = "#FBECEB"
        st_sub = "Restricted zone breach"
    elif cur_st == "CROWD":
        st_col = "#C87D32"
        st_bg = "#FDF3E7"
        st_sub = "Threshold exceeded"
    else:
        st_col = "#3D7A5E"
        st_bg = "#E8F3EE"
        st_sub = "Perimeter secure"

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f'<div class="kpi-card" style="border-top:4px solid #4A6B7C;">'
        f'<div class="kpi-header"><span class="kpi-title">Edge Stream Speed</span><span class="kpi-pill" style="background:#EDF2F4; color:#4A6B7C;">YOLOv8</span></div>'
        f'<div class="kpi-value">{cur_fps:.1f} FPS</div>'
        f'<div class="kpi-foot">Real-time frame throughput</div></div>',
        unsafe_allow_html=True,
    )
    k2.markdown(
        f'<div class="kpi-card" style="border-top:4px solid #C87D32;">'
        f'<div class="kpi-header"><span class="kpi-title">Crowd Monitoring</span><span class="kpi-pill" style="background:#FDF3E7; color:#C87D32;">OCCUPANCY</span></div>'
        f'<div class="kpi-value">{cur_people} People</div>'
        f'<div class="kpi-foot">Active persons in frame</div></div>',
        unsafe_allow_html=True,
    )
    k3.markdown(
        f'<div class="kpi-card" style="border-top:4px solid #B84A4A;">'
        f'<div class="kpi-header"><span class="kpi-title">Instant Alerts</span><span class="kpi-pill" style="background:#FBECEB; color:#B84A4A;">INCIDENTS</span></div>'
        f'<div class="kpi-value">{cur_alerts}</div>'
        f'<div class="kpi-foot">Logged security events</div></div>',
        unsafe_allow_html=True,
    )
    k4.markdown(
        f'<div class="kpi-card" style="border-top:4px solid {st_col};">'
        f'<div class="kpi-header"><span class="kpi-title">Campus Zone Status</span><span class="kpi-pill" style="background:{st_bg}; color:{st_col};">{cur_st}</span></div>'
        f'<div class="kpi-value" style="color:{st_col};">{cur_st}</div>'
        f'<div class="kpi-foot">{st_sub}</div></div>',
        unsafe_allow_html=True,
    )

    c_enh, c_snap, c_log = st.columns((1, 1, 1.3))
    with c_enh:
        st.markdown(
            '<div class="panel-header" style="border-bottom-color:#4A6B7C;"><div class="panel-title">Night / Low-Light Enhanced Feed</div>'
            '<div class="panel-sub">CLAHE adaptive contrast stream</div></div>',
            unsafe_allow_html=True,
        )
        if enh_img is not None:
            st.image(enh_img, use_container_width=True)
        else:
            st.info("Click START on the live feed above.")
    with c_snap:
        st.markdown(
            '<div class="panel-header" style="border-bottom-color:#B84A4A;"><div class="panel-title">Instant Alert Evidence Snapshot</div>'
            '<div class="panel-sub">Automated intrusion capture</div></div>',
            unsafe_allow_html=True,
        )
        if snap_path and os.path.exists(snap_path):
            st.image(snap_path, use_container_width=True)
        else:
            st.info("Step into the shaded Restricted Zone to capture an alert.")
    with c_log:
        st.markdown(
            '<div class="panel-header" style="border-bottom-color:#C87D32;"><div class="panel-title">Control Room Incident Logs</div>'
            '<div class="panel-sub">Latest perimeter &amp; crowd audit trail</div></div>',
            unsafe_allow_html=True,
        )
        if len(log_data) > 0:
            st.dataframe(pd.DataFrame(log_data).head(6), use_container_width=True, height=225)
        else:
            st.info("No security alerts logged yet.")

st.markdown("""
<div class="section-bar">
<span class="section-bar-title">Live Campus CCTV Feed &mdash; Main Gate Perimeter</span>
<span class="section-bar-tag">CAM-01 &bull; WEBRTC STREAM</span>
</div>
""", unsafe_allow_html=True)

ctx = webrtc_streamer(key="campus-live", mode=WebRtcMode.SENDRECV, video_processor_factory=CampusProcessor, media_stream_constraints={"video": True, "audio": False}, async_processing=True)
if ctx.video_processor:
    ctx.video_processor.zone_pct, ctx.video_processor.crowd_max, ctx.video_processor.conf, ctx.video_processor.night, ctx.video_processor.trails = zone_start, crowd_limit, conf_thresh, night_mode, show_trails

st.markdown("---")
render_live_telemetry()