import json
import os
import tempfile
import pandas as pd
import streamlit as st
import config
from src.agent import DroneSecurityAgent
from src.alert_engine import AlertEngine
from src.context_manager import ContextManager
from src.frame_indexer import FrameIndexer
from src.vlm_processor import VLMProcessor

st.set_page_config(
    page_title="FlytBase | Autonomous Drone Security Analyst",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .block-container {
        padding-top: 1.3rem;
        padding-bottom: 2rem;
        max-width: 1420px;
    }

    @keyframes pulseRing {
        0%   { transform: scale(0.85); opacity: 0.95; }
        70%  { transform: scale(1.9); opacity: 0.0; }
        100% { transform: scale(1.9); opacity: 0.0; }
    }
    @keyframes fadeSlideUp {
        from { opacity: 0; transform: translateY(6px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    @keyframes critPulse {
        0%, 100% { box-shadow: 0 0 8px rgba(239, 68, 68, 0.25); }
        50%      { box-shadow: 0 0 18px rgba(239, 68, 68, 0.55); }
    }

    .hero-banner {
        background: radial-gradient(circle at 88% 18%, rgba(37, 99, 235, 0.28), transparent 48%),
                    radial-gradient(circle at 12% 85%, rgba(56, 189, 248, 0.14), transparent 45%),
                    linear-gradient(135deg, #0d1424 0%, #111827 100%);
        border: 1px solid rgba(59, 130, 246, 0.28);
        border-radius: 14px;
        padding: 18px 24px;
        margin-bottom: 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        animation: fadeSlideUp 0.35s ease-out;
    }
    .brand-kicker {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #60a5fa;
        font-family: 'JetBrains Mono', monospace;
        margin-bottom: 4px;
    }
    .hero-title {
        font-size: 1.52rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #f8fafc;
        margin: 0;
    }
    .hero-sub {
        font-size: 0.88rem;
        color: #94a3b8;
        margin: 4px 0 0 0;
    }
    .live-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(37, 99, 235, 0.16);
        border: 1px solid rgba(96, 165, 250, 0.45);
        color: #93c5fd;
        padding: 7px 14px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        font-family: 'JetBrains Mono', monospace;
        white-space: nowrap;
    }
    .live-dot {
        width: 9px;
        height: 9px;
        background: #3b82f6;
        border-radius: 50%;
        position: relative;
    }
    .live-dot::after {
        content: "";
        position: absolute;
        inset: -3px;
        border-radius: 50%;
        border: 2px solid #60a5fa;
        animation: pulseRing 1.6s infinite;
    }

    .kpi-card {
        background: linear-gradient(180deg, rgba(30, 41, 59, 0.55) 0%, rgba(15, 23, 42, 0.88) 100%);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 14px 18px;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(59, 130, 246, 0.55);
    }
    .kpi-label {
        font-size: 0.73rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #94a3b8;
        font-weight: 600;
    }
    .kpi-val {
        font-size: 1.55rem;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 2px;
        font-family: 'JetBrains Mono', monospace;
    }
    .kpi-foot {
        font-size: 0.76rem;
        color: #64748b;
        margin-top: 2px;
    }

    .glass-panel {
        background: rgba(15, 23, 42, 0.82);
        border: 1px solid rgba(59, 130, 246, 0.22);
        border-radius: 12px;
        padding: 16px 18px;
    }
    .panel-tag {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #60a5fa;
        font-weight: 700;
        margin-bottom: 6px;
        font-family: 'JetBrains Mono', monospace;
    }
    .chip {
        display: inline-block;
        background: rgba(37, 99, 235, 0.16);
        color: #93c5fd;
        border: 1px solid rgba(59, 130, 246, 0.35);
        border-radius: 6px;
        padding: 3px 9px;
        font-size: 0.76rem;
        font-family: 'JetBrains Mono', monospace;
        margin: 4px 6px 2px 0;
    }
    .tele-mini {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 10px 12px;
        margin-top: 10px;
    }
    .tele-mini-lbl {
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748b;
        font-weight: 600;
    }
    .tele-mini-val {
        font-size: 0.96rem;
        font-weight: 600;
        color: #f1f5f9;
        margin-top: 2px;
    }

    .alert-box {
        background: rgba(15, 23, 42, 0.92);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 11px;
        padding: 13px 15px;
        margin-bottom: 10px;
    }
    .alert-crit {
        border-left: 4px solid #ef4444;
        animation: critPulse 2.4s infinite;
    }
    .alert-warn { border-left: 4px solid #f59e0b; }
    .alert-info { border-left: 4px solid #3b82f6; }

    .badge-crit { background: rgba(239, 68, 68, 0.18); color: #fca5a5; padding: 2px 8px; border-radius: 999px; font-size: 0.7rem; font-weight: 700; }
    .badge-warn { background: rgba(245, 158, 11, 0.18); color: #fcd34d; padding: 2px 8px; border-radius: 999px; font-size: 0.7rem; font-weight: 700; }
    .badge-info { background: rgba(59, 130, 246, 0.2); color: #93c5fd; padding: 2px 8px; border-radius: 999px; font-size: 0.7rem; font-weight: 700; }

    .dispatch-box {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.14), rgba(15, 23, 42, 0.96));
        border: 1px solid rgba(239, 68, 68, 0.38);
        border-radius: 10px;
        padding: 12px 15px;
        margin-top: 10px;
        font-size: 0.84rem;
        color: #fecaca;
    }
    .summary-card {
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.16), rgba(15, 23, 42, 0.96));
        border: 1px solid rgba(59, 130, 246, 0.38);
        border-left: 4px solid #3b82f6;
        border-radius: 11px;
        padding: 16px 18px;
        color: #eff6ff;
        line-height: 1.55;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


ZONE_COORDS = {
    "Perimeter North": (210, 56),
    "Warehouse": (342, 124),
    "Docking Station": (210, 134),
    "Garage": (78, 124),
    "Main Gate": (210, 206),
    "Perimeter South": (338, 202),
}


def compute_threat_score(obs: dict, ctx: dict, alerts: list) -> int:
    score = 10
    try:
        hour = int(str(obs.get("timestamp", "12:00")).split(":")[0])
    except (ValueError, IndexError):
        hour = 12
    if hour >= 23 or hour < 5:
        score += 22
    objs = set(obs.get("detected_objects") or [])
    if "loitering" in objs:
        score += 35
    if "person" in objs and (hour >= 23 or hour < 5):
        score += 20
    if "flashlight" in objs:
        score += 15
    f150_count = (ctx.get("occurrence_counts") or {}).get("Blue Ford F150", 0)
    if f150_count >= 2:
        score += 18
    for a in alerts:
        if a["severity"] == "CRITICAL":
            score = max(score, 92)
        elif a["severity"] == "WARNING":
            score = max(score, 58)
    return min(score, 100)


def render_tactical_map(active_zone: str, alert_zones: set, drone_tele: dict) -> str:
    dx, dy = ZONE_COORDS.get(active_zone, (210, 134))
    beacon_y = dy - 24
    zone_parts = []
    for z_name, (zx, zy) in ZONE_COORDS.items():
        is_active = z_name == active_zone
        has_alert = z_name in alert_zones
        stroke = "#ef4444" if has_alert else ("#3b82f6" if is_active else "#334155")
        fill = "rgba(239,68,68,0.18)" if has_alert else ("rgba(37,99,235,0.22)" if is_active else "#0f172a")
        zone_parts.append(
            f'<rect x="{zx - 55}" y="{zy - 15}" width="110" height="30" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>'
            f'<text x="{zx}" y="{zy + 4}" text-anchor="middle" fill="#f1f5f9" font-size="10.5" font-family="Inter, sans-serif" font-weight="600">{z_name}</text>'
        )

    svg_html = (
        '<svg viewBox="0 0 420 252" width="100%" style="background:#080c15;border:1px solid #1e293b;border-radius:12px;display:block;">'
        '<defs><pattern id="grid" width="24" height="24" patternUnits="userSpaceOnUse">'
        '<path d="M 24 0 L 0 0 0 24" fill="none" stroke="rgba(148,163,184,0.08)" stroke-width="1"/>'
        '</pattern></defs>'
        '<rect width="420" height="252" fill="url(#grid)"/>'
        '<rect x="16" y="16" width="388" height="214" rx="14" fill="none" stroke="#1e293b" stroke-dasharray="5,5" stroke-width="1.5"/>'
        f'<line x1="210" y1="134" x2="{dx}" y2="{beacon_y}" stroke="#3b82f6" stroke-width="1.5" stroke-dasharray="4,3" opacity="0.75"/>'
        f'{"".join(zone_parts)}'
        f'<circle cx="{dx}" cy="{beacon_y}" r="11" fill="none" stroke="#60a5fa" stroke-width="1.6" opacity="0.7">'
        '<animate attributeName="r" from="5" to="17" dur="1.6s" repeatCount="indefinite"/>'
        '<animate attributeName="opacity" from="0.95" to="0" dur="1.6s" repeatCount="indefinite"/>'
        '</circle>'
        f'<circle cx="{dx}" cy="{beacon_y}" r="5.5" fill="#2563eb" stroke="#f8fafc" stroke-width="1.5"/>'
        f'<text x="16" y="244" fill="#64748b" font-size="9.5" font-family="JetBrains Mono, monospace">'
        f'UAV LOCK: {active_zone.upper()} | ALT {drone_tele.get("altitude", 0)}m | BAT {drone_tele.get("battery", 0)}%'
        '</text></svg>'
    )
    return svg_html


def load_sample_stream():
    with open(config.SAMPLE_STREAM_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def init_pipeline(vlm_mode: str = "simulated"):
    stream = load_sample_stream()
    processor = VLMProcessor(mode=vlm_mode)
    indexer = FrameIndexer(db_path=config.DB_PATH)
    indexer.clear()
    context_mgr = ContextManager()
    alert_engine = AlertEngine()

    processed_records = []
    for record in stream:
        obs = processor.process_frame(record)
        indexer.index_frame(obs)
        obs_dict = obs.to_dict()
        ctx = context_mgr.update(obs_dict)
        alerts = [a.to_dict() for a in alert_engine.evaluate(obs_dict, ctx)]
        risk = compute_threat_score(obs_dict, ctx, alerts)
        processed_records.append(
            {
                "obs": obs_dict,
                "ctx": ctx,
                "alerts": alerts,
                "risk_score": risk,
            }
        )

    agent = DroneSecurityAgent(indexer, context_mgr, alert_engine)
    st.session_state["pipeline_ready"] = True
    st.session_state["records"] = processed_records
    st.session_state["indexer"] = indexer
    st.session_state["context_mgr"] = context_mgr
    st.session_state["alert_engine"] = alert_engine
    st.session_state["agent"] = agent
    st.session_state["frame_cursor"] = len(processed_records)
    st.session_state["qa_history"] = []
    st.session_state["summary_result"] = None


if "pipeline_ready" not in st.session_state:
    init_pipeline("simulated")

total_frames = len(st.session_state["records"])

with st.sidebar:
    st.markdown("### 🛸 FlytBase Dock Controls")
    selected_mode = st.selectbox("Vision Pipeline Mode", ["simulated", "api_vlm"], index=0)
    if st.button("Re-Initialize Patrol Stream", width="stretch"):
        init_pipeline(selected_mode)
        st.rerun()

    st.markdown("---")
    st.markdown("### 🎞️ Patrol Timeline Scrubber")
    cursor = st.slider("Frames Processed", min_value=1, max_value=total_frames, value=st.session_state["frame_cursor"])
    st.session_state["frame_cursor"] = cursor

    c1, c2, c3 = st.columns(3)
    if c1.button("⏮️ 1", width="stretch"):
        st.session_state["frame_cursor"] = 1
        st.rerun()
    if c2.button("⏭️ +1", width="stretch") and cursor < total_frames:
        st.session_state["frame_cursor"] = cursor + 1
        st.rerun()
    if c3.button("⏩ All", width="stretch"):
        st.session_state["frame_cursor"] = total_frames
        st.rerun()

    st.markdown("---")
    records_preview = st.session_state["records"][: st.session_state["frame_cursor"]]
    export_payload = json.dumps(
        {
            "frames_processed": len(records_preview),
            "alerts": [a for r in records_preview for a in r["alerts"]],
            "logs": [r["ctx"]["log_line"] for r in records_preview],
        },
        indent=2,
    )
    st.download_button(
        label="📥 Export Incident Dossier (JSON)",
        data=export_payload,
        file_name="flytbase_security_dossier.json",
        mime="application/json",
        width="stretch",
    )

    st.markdown("---")
    llm_badge = "Groq `gpt-oss-20b`" if config.GROQ_API_KEY else "Deterministic Fallback"
    st.caption(f"Reasoning Engine: **{llm_badge}**")
    st.caption(f"Vector + SQL Store: `{config.DB_PATH}`")

records = st.session_state["records"][: st.session_state["frame_cursor"]]
indexer: FrameIndexer = st.session_state["indexer"]
agent: DroneSecurityAgent = st.session_state["agent"]

active_alerts = [a for r in records for a in r["alerts"]]
critical_count = sum(1 for a in active_alerts if a["severity"] == "CRITICAL")
avg_latency = round(sum(r["obs"]["latency_ms"] for r in records) / max(len(records), 1), 2)
peak_risk = max(r["risk_score"] for r in records)

st.markdown(
    """
    <div class="hero-banner">
        <div>
            <div class="brand-kicker">FLYTBASE AUTONOMOUS SECURITY OPS</div>
            <h1 class="hero-title">Drone Security Analyst Agent</h1>
            <p class="hero-sub">Real-time perimeter telemetry, temporal entity memory, hybrid rule/LLM alerting, and frame-by-frame semantic indexing.</p>
        </div>
        <div class="live-pill"><span class="live-dot"></span>DOCK ONLINE · AUTONOMOUS</div>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
k1.markdown(
    f"<div class='kpi-card'><div class='kpi-label'>Frames Indexed</div><div class='kpi-val'>{len(records)}/{total_frames}</div><div class='kpi-foot'>SQLite + TF-IDF active</div></div>",
    unsafe_allow_html=True,
)
k2.markdown(
    f"<div class='kpi-card'><div class='kpi-label'>Critical Threats</div><div class='kpi-val' style='color:#f87171;'>{critical_count}</div><div class='kpi-foot'>{len(active_alerts)} total shift alerts</div></div>",
    unsafe_allow_html=True,
)
k3.markdown(
    f"<div class='kpi-card'><div class='kpi-label'>Peak Threat Score</div><div class='kpi-val' style='color:#fbbf24;'>{peak_risk}/100</div><div class='kpi-foot'>Temporal + zone risk model</div></div>",
    unsafe_allow_html=True,
)
k4.markdown(
    f"<div class='kpi-card'><div class='kpi-label'>Pipeline Latency</div><div class='kpi-val' style='color:#60a5fa;'>{avg_latency} ms</div><div class='kpi-foot'>Per-frame ingest & index</div></div>",
    unsafe_allow_html=True,
)

st.write("")

tab_ops, tab_index, tab_agent, tab_vlm = st.tabs(
    [
        "🛰️ Tactical Ops & Radar",
        "🗂️ Frame-by-Frame Indexer",
        "🧠 Shift Summary & Analyst Q&A",
        "👁️ VLM Single-Frame Lab",
    ]
)

with tab_ops:
    latest = records[-1]
    obs = latest["obs"]
    tele = obs["telemetry"]
    alert_zones = {a["zone"] for a in active_alerts if a["severity"] in ("CRITICAL", "WARNING")}

    col_scene, col_map = st.columns([1.22, 1], gap="large")

    with col_scene:
        st.markdown(
            f"""
            <div class="glass-panel">
                <div class="panel-tag">LIVE FEED · {obs['frame_id']} · {obs['timestamp']} · RISK {latest['risk_score']}/100</div>
                <div style="font-size:1.06rem;font-weight:600;color:#f8fafc;margin-bottom:10px;">{obs['caption']}</div>
                <div>{"".join(f"<span class='chip'>{o}</span>" for o in obs["detected_objects"]) or "<span class='chip'>clear_scene</span>"}</div>
                <div style="margin-top:12px;font-size:0.84rem;color:#94a3b8;">
                    <strong>Context Memory:</strong> {latest['ctx']['log_line']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if any(a["severity"] == "CRITICAL" for a in latest["alerts"]):
            st.markdown(
                f"""
                <div class="dispatch-box">
                    <strong>⚡ AUTONOMOUS DOCK RESPONSE TRIGGERED ({obs['zone']}):</strong><br/>
                    1. Hold drone hover at {tele.get('altitude', 14)}m above {obs['zone']} · 2. Activate strobe & perimeter floodlights · 3. Lock evidence frames & notify guard dispatch.
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")
        st.markdown("##### 📈 24-Hour Threat Risk Timeline")
        risk_df = pd.DataFrame(
            [{"Time": r["obs"]["timestamp"], "Threat Risk Score": r["risk_score"]} for r in records]
        ).set_index("Time")
        st.area_chart(risk_df, height=175, color="#2563eb")

    with col_map:
        st.markdown("##### 🗺️ Geofenced Property Radar")
        st.markdown(render_tactical_map(obs["zone"], alert_zones, tele), unsafe_allow_html=True)
        t1, t2, t3 = st.columns(3)
        t1.markdown(
            f"<div class='tele-mini'><div class='tele-mini-lbl'>Active Zone</div><div class='tele-mini-val'>{obs['zone']}</div></div>",
            unsafe_allow_html=True,
        )
        t2.markdown(
            f"<div class='tele-mini'><div class='tele-mini-lbl'>Altitude</div><div class='tele-mini-val'>{tele.get('altitude', 0)} m</div></div>",
            unsafe_allow_html=True,
        )
        t3.markdown(
            f"<div class='tele-mini'><div class='tele-mini-lbl'>Battery</div><div class='tele-mini-val'>{tele.get('battery', 0)}%</div></div>",
            unsafe_allow_html=True,
        )

    st.divider()
    col_a, col_l = st.columns([1, 1.15], gap="large")

    with col_a:
        st.markdown("##### 🚨 Real-Time Security & Telemetry Alerts")
        if not active_alerts:
            st.info("No security anomalies triggered in this frame window.")
        else:
            for alert in reversed(active_alerts):
                sev = alert["severity"]
                box_cls = "alert-crit" if sev == "CRITICAL" else ("alert-warn" if sev == "WARNING" else "alert-info")
                badge_cls = "badge-crit" if sev == "CRITICAL" else ("badge-warn" if sev == "WARNING" else "badge-info")
                st.markdown(
                    f"""
                    <div class="alert-box {box_cls}">
                        <span class="{badge_cls}">{sev}</span>
                        <strong style="color:#f8fafc;">{alert['message']}</strong>
                        <div style="font-size:0.78rem;color:#94a3b8;margin-top:5px;">
                            Zone: {alert['zone']} · Trigger: <code>{alert['rule']}</code>
                        </div>
                        <div style="font-size:0.84rem;color:#cbd5e1;margin-top:6px;">
                            👉 {alert['recommendation']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with col_l:
        st.markdown("##### 📋 Chronological Context & Entity Log")
        st.dataframe(
            [
                {
                    "Time": r["obs"]["timestamp"],
                    "Frame": r["obs"]["frame_id"],
                    "Zone": r["obs"]["zone"],
                    "Risk": r["risk_score"],
                    "Context Event Log": r["ctx"]["log_line"],
                }
                for r in reversed(records)
            ],
            width="stretch",
            hide_index=True,
            height=410,
            column_config={
                "Time": st.column_config.TextColumn(width="small"),
                "Frame": st.column_config.TextColumn(width="small"),
                "Zone": st.column_config.TextColumn(width="medium"),
                "Risk": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d", width="small"),
                "Context Event Log": st.column_config.TextColumn(width="large"),
            },
        )

with tab_index:
    st.markdown("#### Cross-Domain Frame-by-Frame Index Search")
    mode = st.radio(
        "Query Mode",
        ["Object Keyword", "Time Range", "Property Zone", "Semantic Vector Search"],
        horizontal=True,
    )

    matches = []
    if mode == "Object Keyword":
        kw = st.text_input("Object keyword", value="truck")
        if kw.strip():
            matches = indexer.query_by_object(kw)
    elif mode == "Time Range":
        c1, c2 = st.columns(2)
        t1 = c1.text_input("Start (HH:MM)", value="00:00")
        t2 = c2.text_input("End (HH:MM)", value="01:00")
        matches = indexer.query_by_time_range(t1.strip(), t2.strip())
    elif mode == "Property Zone":
        z = st.selectbox("Zone", config.PROPERTY_ZONES)
        matches = indexer.query_by_zone(z)
    else:
        sq = st.text_input("Natural-language query", value="person loitering near gate at midnight")
        if sq.strip():
            matches = indexer.semantic_search(sq, top_k=6)

    st.caption(f"Indexed records matched: **{len(matches)}**")
    if matches:
        st.dataframe(
            [
                {
                    "Time": m["timestamp"],
                    "Frame": m["frame_id"],
                    "Zone": m["zone"],
                    "Visual Caption": m["caption"],
                    "Tagged Objects": ", ".join(m["detected_objects"]) or "-",
                    "Similarity": m.get("similarity_score", "-"),
                }
                for m in matches
            ],
            width="stretch",
            hide_index=True,
        )

with tab_agent:
    st.markdown("#### Automated Patrol Summarizer & Follow-Up Analyst")
    if st.button("✨ Generate 1-Sentence Patrol Summary", type="primary"):
        with st.spinner("Synthesizing patrol intelligence..."):
            st.session_state["summary_result"] = agent.generate_patrol_summary()

    if st.session_state["summary_result"]:
        sr = st.session_state["summary_result"]
        st.markdown(
            f"<div class='summary-card'><strong>Executive Summary ({sr['source']}):</strong><br/>{sr['one_sentence_summary']}</div>",
            unsafe_allow_html=True,
        )
        with st.expander("Detailed Shift Breakdown", expanded=True):
            for item in sr["highlights"]:
                st.write(f"- {item}")

    st.markdown("---")
    st.markdown("**Ask Follow-Up Security Questions**")
    b1, b2, b3 = st.columns(3)
    preset = None
    if b1.button("What objects were in the video?", width="stretch"):
        preset = "What objects were in the video?"
    if b2.button("How many times did the blue Ford F150 appear?", width="stretch"):
        preset = "How many times did the blue Ford F150 appear and where?"
    if b3.button("Were there any midnight security alerts?", width="stretch"):
        preset = "Were there any midnight security alerts?"

    with st.form("qa_chat_form", clear_on_submit=True):
        q_in = st.text_input("Ask a question over indexed frames", placeholder="e.g., Summarize all activity near the Warehouse")
        sent = st.form_submit_button("Ask Analyst Agent")

    active_q = preset or (q_in.strip() if sent and q_in.strip() else None)
    if active_q:
        with st.spinner("Running LangChain tool-calling lookup..."):
            ans = agent.answer_followup(active_q)
        st.session_state["qa_history"].append((active_q, ans))

    for q_txt, a_txt in reversed(st.session_state["qa_history"]):
        st.markdown(f"**🧑 Operator:** {q_txt}")
        st.markdown(a_txt)
        st.markdown("---")

with tab_vlm:
    st.markdown("#### Single-Frame VLM & Telemetry Test Bench")
    v_mode = st.selectbox("Inference Backend", ["simulated", "api_vlm", "local_blip_clip"])
    c_z, c_t = st.columns(2)
    z_val = c_z.selectbox("Zone", config.PROPERTY_ZONES, key="lab_zone")
    t_val = c_t.text_input("Timestamp (HH:MM)", value="00:01", key="lab_time")

    if v_mode in ("simulated", "api_vlm"):
        cap_val = st.text_input("Frame observation text", value="Blue Ford F150 parked near garage")
        if st.button("Run Frame Analysis"):
            proc = VLMProcessor(mode=v_mode)
            obs_out = proc.process_frame(
                {
                    "frame_id": "FRM-LAB",
                    "timestamp": t_val,
                    "telemetry": {"lat": 17.448, "lon": 78.391, "altitude": 14.0, "zone": z_val, "battery": 86},
                    "caption": cap_val,
                }
            )
            st.json(obs_out.to_dict())
    else:
        up_img = st.file_uploader("Upload security image (JPG/PNG)", type=["jpg", "jpeg", "png"])
        if up_img and st.button("Run BLIP + CLIP Vision"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                tmp.write(up_img.read())
                tmp_path = tmp.name
            try:
                proc = VLMProcessor(mode="local_blip_clip")
                obs_out = proc.process_frame(
                    {
                        "frame_id": "FRM-VISION",
                        "timestamp": t_val,
                        "telemetry": {"lat": 17.448, "lon": 78.391, "altitude": 14.0, "zone": z_val, "battery": 90},
                        "image_path": tmp_path,
                    }
                )
                st.json(obs_out.to_dict())
            except Exception as err:
                st.error(f"Local BLIP/CLIP error: {err}")
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)