"""Rimba RVM — Konsol Web Reverse Vending Machine berbasis Streamlit."""

import io
import json
import threading
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

try:
    import av
    from streamlit_webrtc import WebRtcMode, webrtc_streamer

    WEBRTC_AVAILABLE = True
except ImportError:
    av = None
    WebRtcMode = None
    webrtc_streamer = None
    WEBRTC_AVAILABLE = False

from core import DEFAULT_MODEL_PATH, jelaskan_kelas, muat_model, prediksi

BASE_DIR = Path(__file__).resolve().parent
METRICS_PATH = BASE_DIR / "models" / "metrics.json"

POINTS_MAP: dict[str, int] = {
    "Bottle_Kecil": 5,
    "Bottle_Sedang": 10,
    "Bottle_Besar": 15,
    "Bottle_Jumbo": 20,
    "Can": 10,
    "Reject": 0,
}

st.set_page_config(
    page_title="Rimba RVM — Pemilah Botol & Kaleng",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def ambil_css_tema(dark_mode: bool) -> str:
    if dark_mode:
        palette = {
            "bg": "#141315",
            "bg_glow": "radial-gradient(circle at 18% 12%, rgba(249, 115, 22, 0.14), transparent 42%), radial-gradient(circle at 82% 18%, rgba(16, 185, 129, 0.14), transparent 40%), radial-gradient(circle at 50% 90%, rgba(168, 85, 247, 0.08), transparent 45%)",
            "surface": "rgba(34, 33, 38, 0.72)",
            "surface_solid": "#222126",
            "surface_alt": "rgba(255, 255, 255, 0.06)",
            "border": "rgba(255, 255, 255, 0.10)",
            "text": "#F5F5F7",
            "muted": "#A1A1AA",
            "accent": "#22C55E",
            "accent_2": "#F97316",
            "accent_soft": "rgba(34, 197, 94, 0.14)",
            "hero_bg": "linear-gradient(135deg, rgba(48, 44, 52, 0.85) 0%, rgba(30, 35, 34, 0.88) 55%, rgba(20, 48, 38, 0.85) 100%)",
            "glass_bar": "rgba(255, 255, 255, 0.08)",
            "btn_bg": "#FFFFFF",
            "btn_text": "#111113",
            "ok_bg": "rgba(34, 197, 94, 0.16)",
            "ok_text": "#4ADE80",
            "ok_border": "rgba(34, 197, 94, 0.40)",
            "bad_bg": "rgba(244, 63, 94, 0.16)",
            "bad_text": "#FB7185",
            "bad_border": "rgba(244, 63, 94, 0.40)",
            "track": "rgba(255, 255, 255, 0.10)",
            "shadow": "0 18px 40px rgba(0, 0, 0, 0.38)",
        }
    else:
        palette = {
            "bg": "#F2F4F7",
            "bg_glow": "radial-gradient(circle at 15% 10%, rgba(16, 185, 129, 0.10), transparent 40%), radial-gradient(circle at 85% 15%, rgba(249, 115, 22, 0.08), transparent 38%)",
            "surface": "rgba(255, 255, 255, 0.82)",
            "surface_solid": "#FFFFFF",
            "surface_alt": "rgba(15, 23, 42, 0.04)",
            "border": "rgba(15, 23, 42, 0.08)",
            "text": "#111827",
            "muted": "#6B7280",
            "accent": "#10B981",
            "accent_2": "#F97316",
            "accent_soft": "rgba(16, 185, 129, 0.10)",
            "hero_bg": "linear-gradient(135deg, #1E293B 0%, #1F2937 55%, #064E3B 100%)",
            "glass_bar": "rgba(255, 255, 255, 0.14)",
            "btn_bg": "#FFFFFF",
            "btn_text": "#111827",
            "ok_bg": "#DCFCE7",
            "ok_text": "#047857",
            "ok_border": "#86EFAC",
            "bad_bg": "#FFE4E6",
            "bad_text": "#BE123C",
            "bad_border": "#FDA4AF",
            "track": "rgba(15, 23, 42, 0.08)",
            "shadow": "0 12px 32px rgba(15, 23, 42, 0.08)",
        }

    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

:root {{
  --bg: {palette["bg"]};
  --surface: {palette["surface"]};
  --surface-solid: {palette["surface_solid"]};
  --surface-alt: {palette["surface_alt"]};
  --border: {palette["border"]};
  --text: {palette["text"]};
  --muted: {palette["muted"]};
  --accent: {palette["accent"]};
  --accent-2: {palette["accent_2"]};
  --accent-soft: {palette["accent_soft"]};
  --glass-bar: {palette["glass_bar"]};
  --btn-bg: {palette["btn_bg"]};
  --btn-text: {palette["btn_text"]};
  --ok-bg: {palette["ok_bg"]};
  --ok-text: {palette["ok_text"]};
  --ok-border: {palette["ok_border"]};
  --bad-bg: {palette["bad_bg"]};
  --bad-text: {palette["bad_text"]};
  --bad-border: {palette["bad_border"]};
  --track: {palette["track"]};
  --shadow: {palette["shadow"]};
}}

html, body, [class*="css"] {{
  font-family: 'Plus Jakarta Sans', sans-serif;
  color: var(--text);
}}

.stApp {{
  background-color: var(--bg);
  background-image: {palette["bg_glow"]};
  color: var(--text);
}}

#MainMenu {{visibility: hidden;}}
footer {{visibility: hidden;}}
header[data-testid="stHeader"] {{
  background: transparent;
}}

[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapseButton"] {{
  background-color: var(--surface) !important;
  backdrop-filter: blur(12px) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  color: var(--text) !important;
}}

[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="stSidebarCollapseButton"] svg,
header[data-testid="stHeader"] button svg {{
  color: var(--text) !important;
  fill: var(--text) !important;
  opacity: 1 !important;
}}

.block-container {{
  padding-top: 1.4rem;
  padding-bottom: 3rem;
  max-width: 1200px;
}}

section[data-testid="stSidebar"] {{
  background-color: var(--surface-solid);
  border-right: 1px solid var(--border);
}}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span {{
  color: var(--text);
}}

.bento-top {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 1.15rem;
}}

.bento-brand {{
  font-size: 1.45rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--text);
  margin: 0;
}}

.status-pill {{
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  font-weight: 500;
  padding: 0.35rem 0.85rem;
  border-radius: 999px;
  background: var(--surface);
  backdrop-filter: blur(14px);
  border: 1px solid var(--border);
  color: var(--muted);
}}

.status-dot {{
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--accent);
  box-shadow: 0 0 8px var(--accent);
}}

.bento-grid {{
  display: grid;
  grid-template-columns: 1.55fr 1fr;
  gap: 1rem;
  margin-bottom: 1.4rem;
}}

.bento-hero {{
  position: relative;
  background: {palette["hero_bg"]};
  border: 1px solid rgba(255, 255, 255, 0.14);
  border-radius: 22px;
  padding: 1.75rem 1.85rem 1.45rem 1.85rem;
  box-shadow: var(--shadow);
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  overflow: hidden;
  color: #FFFFFF;
}}

.bento-hero::after {{
  content: "";
  position: absolute;
  width: 240px;
  height: 240px;
  right: -50px;
  top: -60px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(249, 115, 22, 0.28) 0%, transparent 68%);
  pointer-events: none;
}}

.bento-kicker {{
  font-size: 0.78rem;
  color: rgba(255, 255, 255, 0.72);
  margin-bottom: 0.45rem;
}}

.bento-headline {{
  font-size: 2rem;
  font-weight: 700;
  letter-spacing: -0.025em;
  line-height: 1.15;
  margin: 0 0 0.55rem 0;
  color: #FFFFFF;
}}

.bento-sub {{
  font-size: 0.9rem;
  color: rgba(255, 255, 255, 0.75);
  max-width: 440px;
  margin: 0 0 1.35rem 0;
}}

.glass-metrics {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.75rem;
  background: var(--glass-bar);
  backdrop-filter: blur(18px);
  border: 1px solid rgba(255, 255, 255, 0.14);
  border-radius: 16px;
  padding: 0.9rem 1.1rem;
}}

.gm-val {{
  font-family: 'JetBrains Mono', monospace;
  font-size: 1.45rem;
  font-weight: 700;
  color: #FFFFFF;
  line-height: 1.1;
}}

.gm-lbl {{
  display: flex;
  align-items: center;
  gap: 0.35rem;
  font-size: 0.74rem;
  color: rgba(255, 255, 255, 0.74);
  margin-top: 0.28rem;
}}

.gm-dot {{
  width: 6px;
  height: 6px;
  border-radius: 50%;
}}

.bento-side {{
  display: flex;
  flex-direction: column;
  gap: 1rem;
}}

.bento-card {{
  background: var(--surface);
  backdrop-filter: blur(18px);
  border: 1px solid var(--border);
  border-radius: 22px;
  padding: 1.25rem 1.35rem;
  box-shadow: var(--shadow);
  flex: 1;
}}

.bento-card-title {{
  font-size: 0.84rem;
  font-weight: 600;
  color: var(--muted);
  margin-bottom: 0.5rem;
}}

.bento-big-num {{
  font-family: 'JetBrains Mono', monospace;
  font-size: 1.9rem;
  font-weight: 700;
  color: var(--accent);
  line-height: 1.1;
}}

.bento-card-note {{
  font-size: 0.8rem;
  color: var(--muted);
  margin-top: 0.35rem;
}}

/* Liquid-Glass Capsule Navigation */
div[data-testid="stHorizontalBlock"]:has(button[kind="primary"]),
div[data-testid="stHorizontalBlock"]:has(button[kind="secondary"]) {{
  background: linear-gradient(135deg, rgba(255, 255, 255, 0.10) 0%, rgba(255, 255, 255, 0.03) 100%);
  backdrop-filter: blur(22px);
  -webkit-backdrop-filter: blur(22px);
  border: 1px solid rgba(255, 255, 255, 0.20);
  border-radius: 999px;
  padding: 0.38rem 0.45rem;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.22), 0 10px 28px rgba(0, 0, 0, 0.28);
  margin-bottom: 1.25rem;
  gap: 0.4rem !important;
}}

button[kind="primary"] {{
  background: linear-gradient(135deg, rgba(255, 255, 255, 0.24) 0%, rgba(255, 255, 255, 0.10) 100%) !important;
  color: var(--text) !important;
  border: 1px solid rgba(255, 255, 255, 0.32) !important;
  border-radius: 999px !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.35), 0 4px 14px rgba(0, 0, 0, 0.20) !important;
  font-weight: 600 !important;
}}

button[kind="secondary"] {{
  background: transparent !important;
  color: var(--muted) !important;
  border: 1px solid transparent !important;
  border-radius: 999px !important;
  box-shadow: none !important;
  font-weight: 500 !important;
}}

button[kind="secondary"]:hover {{
  background: rgba(255, 255, 255, 0.08) !important;
  color: var(--text) !important;
}}

/* Pastikan teks, label, dan ikon native Streamlit terbaca di Mode Malam & Terang */
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
[data-testid="stRadio"] label,
[data-testid="stRadio"] p,
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] svg,
[data-testid="stMetricLabel"] p,
[data-testid="stMetricValue"],
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] svg,
[data-testid="stAlert"] p,
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {{
  color: var(--text) !important;
}}

[data-testid="stFileUploaderDropzone"] button,
[data-testid="stCameraInput"] button {{
  background-color: var(--btn-bg) !important;
  color: var(--btn-text) !important;
  border: none !important;
  border-radius: 999px !important;
  font-weight: 600 !important;
}}

[data-testid="stFileUploaderDropzone"] button span,
[data-testid="stFileUploaderDropzone"] button p,
[data-testid="stCameraInput"] button span,
[data-testid="stCameraInput"] button p {{
  color: var(--btn-text) !important;
}}

[data-testid="stExpander"] {{
  background-color: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px !important;
}}

[data-testid="stAlert"],
[data-testid="stAlert"] > div {{
  background-color: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px !important;
  color: var(--text) !important;
}}

[data-testid="stFileUploaderDropzone"] {{
  background-color: var(--surface);
  backdrop-filter: blur(14px);
  border: 1.5px dashed var(--border);
  border-radius: 20px;
  padding: 1.25rem;
}}

.stButton > button {{
  background-color: var(--btn-bg);
  color: var(--btn-text);
  border: none;
  border-radius: 999px;
  font-weight: 600;
  font-size: 0.86rem;
  padding: 0.48rem 1.1rem;
}}

.stButton > button:hover {{
  opacity: 0.9;
  color: var(--btn-text);
}}

.specimen-card {{
  background-color: var(--surface);
  backdrop-filter: blur(18px);
  border: 1px solid var(--border);
  border-radius: 20px;
  padding: 1.3rem 1.45rem;
  box-shadow: var(--shadow);
  margin-bottom: 1rem;
}}

.specimen-card.rejected {{
  border-color: var(--bad-border);
}}

.status-badge {{
  display: inline-block;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  padding: 0.28rem 0.75rem;
  border-radius: 999px;
  margin-bottom: 0.7rem;
}}

.status-badge.ok {{
  background-color: var(--ok-bg);
  color: var(--ok-text);
  border: 1px solid var(--ok-border);
}}

.status-badge.bad {{
  background-color: var(--bad-bg);
  color: var(--bad-text);
  border: 1px solid var(--bad-border);
}}

.specimen-meta {{
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  color: var(--muted);
  margin-bottom: 0.45rem;
}}

.specimen-label {{
  font-size: 1.75rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  line-height: 1.15;
  color: var(--text);
  margin: 0;
}}

.specimen-detail {{
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.8rem;
  color: var(--muted);
  margin-top: 0.28rem;
  padding-bottom: 0.8rem;
  border-bottom: 1px solid var(--border);
}}

.specimen-conf-row {{
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  margin-top: 0.8rem;
  margin-bottom: 0.7rem;
  font-size: 0.86rem;
  color: var(--muted);
}}

.specimen-conf-val {{
  font-family: 'JetBrains Mono', monospace;
  font-weight: 600;
  font-size: 1rem;
  color: var(--text);
}}

.prob-section-title {{
  font-size: 0.72rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
  margin: 0.7rem 0 0.5rem 0;
}}

.prob-item {{
  margin-bottom: 0.52rem;
}}

.prob-head {{
  display: flex;
  justify-content: space-between;
  font-size: 0.82rem;
  margin-bottom: 0.22rem;
  color: var(--text);
}}

.prob-name {{
  font-weight: 500;
}}

.prob-pct {{
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.76rem;
  color: var(--muted);
}}

.prob-track {{
  width: 100%;
  height: 7px;
  background-color: var(--track);
  border-radius: 999px;
  overflow: hidden;
}}

.prob-fill {{
  height: 100%;
  background: linear-gradient(90deg, var(--accent) 0%, var(--accent-2) 100%);
  border-radius: 999px;
}}

.prob-fill.secondary {{
  background: var(--muted);
  opacity: 0.35;
}}

.field-note {{
  background-color: var(--surface);
  backdrop-filter: blur(12px);
  border: 1px solid var(--border);
  padding: 0.8rem 1rem;
  border-radius: 14px;
  font-size: 0.88rem;
  color: var(--muted);
  margin: 0.5rem 0 1rem 0;
}}

.sidebar-badge {{
  background-color: var(--surface-alt);
  border: 1px solid var(--border);
  padding: 0.75rem 0.85rem;
  border-radius: 14px;
  font-size: 0.82rem;
  margin-bottom: 0.75rem;
  color: var(--text);
}}

.sidebar-mono {{
  font-family: 'JetBrains Mono', monospace;
  color: var(--accent);
  font-weight: 600;
}}

@media (max-width: 820px) {{
  .bento-grid {{
    grid-template-columns: 1fr;
  }}
}}
</style>
"""


def buat_html_header(val_acc: float) -> str:
    return (
        '<div class="bento-top">'
        '<h1 class="bento-brand">Rimba Vision by Dhani & Tino</h1>'
        f'<div class="status-pill"><span class="status-dot"></span>Model Aktif &middot; {val_acc:.1%}</div>'
        '</div>'
    )


@st.cache_resource
def ambil_model_cache():
    return muat_model(DEFAULT_MODEL_PATH)


@st.cache_resource
def ambil_state_realtime() -> dict[str, Any]:
    return {
        "lock": threading.Lock(),
        "threshold": 0.55,
        "frame_count": 0,
        "last_group": "Menunggu frame...",
        "last_detail": "",
        "last_prob": 0.0,
    }


def atur_tab_aktif(tab_name: str) -> None:
    st.session_state.active_tab = tab_name


def inisialisasi_state_sesi() -> None:
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = True
    if "active_tab" not in st.session_state:
        st.session_state.active_tab = "Unggah Gambar"
    if "accepted_count" not in st.session_state:
        st.session_state.accepted_count = 0
    if "rejected_count" not in st.session_state:
        st.session_state.rejected_count = 0
    if "total_points" not in st.session_state:
        st.session_state.total_points = 0
    if "seen_keys" not in st.session_state:
        st.session_state.seen_keys = set()


def catat_pindaian(scan_key: str, top_class: str, top_prob: float, threshold: float) -> None:
    if scan_key in st.session_state.seen_keys:
        return
    st.session_state.seen_keys.add(scan_key)
    accepted = (top_prob >= threshold) and (top_class != "Reject")
    if accepted:
        st.session_state.accepted_count += 1
        st.session_state.total_points += POINTS_MAP.get(top_class, 5)
    else:
        st.session_state.rejected_count += 1


def muat_metrik() -> dict[str, Any] | None:
    if not METRICS_PATH.exists():
        return None
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def format_tampilan_kelas(class_name: str) -> str:
    group, detail = jelaskan_kelas(class_name)
    if class_name.startswith("Bottle_") and detail:
        return f"{group} ({detail})"
    if class_name == "Can":
        return "Kaleng"
    if class_name == "Reject":
        return "Kosong (Reject)"
    return class_name


def tampilkan_dasbor_bento(val_acc: float, num_classes: int) -> None:
    html_bento = (
        '<div class="bento-grid">'
        '<div class="bento-hero">'
        '<div>'
        '<div class="bento-kicker">Smart Reverse Vending</div>'
        '<h2 class="bento-headline">Klasifikasi Botol<br/>&amp; Kaleng Otomatis</h2>'
        '<p class="bento-sub">Unggah foto atau gunakan kamera untuk mengenali ukuran botol dan kaleng secara instan.</p>'
        '</div>'
        '<div class="glass-metrics">'
        '<div>'
        f'<div class="gm-val">{st.session_state.accepted_count}</div>'
        '<div class="gm-lbl"><span class="gm-dot" style="background:#4ADE80;"></span>Diterima</div>'
        '</div>'
        '<div>'
        f'<div class="gm-val">{st.session_state.rejected_count}</div>'
        '<div class="gm-lbl"><span class="gm-dot" style="background:#FB7185;"></span>Ditolak</div>'
        '</div>'
        '<div>'
        f'<div class="gm-val">{st.session_state.total_points}</div>'
        '<div class="gm-lbl"><span class="gm-dot" style="background:#F97316;"></span>Total Poin</div>'
        '</div>'
        '</div>'
        '</div>'
        '<div class="bento-side">'
        '<div class="bento-card">'
        '<div class="bento-card-title">Akurasi Model</div>'
        f'<div class="bento-big-num">{val_acc:.1%}</div>'
        '<div class="bento-card-note">MobileNetV3-Small &middot; Validasi</div>'
        '</div>'
        '<div class="bento-card">'
        '<div class="bento-card-title">Kategori Aktif</div>'
        f'<div class="bento-big-num" style="color:var(--text);">{num_classes} Kelas</div>'
        '<div class="bento-card-note">Kecil, Sedang, Besar, Jumbo, Kaleng, Reject</div>'
        '</div>'
        '</div>'
        '</div>'
    )
    st.markdown(html_bento, unsafe_allow_html=True)


def tampilkan_kartu_hasil(
    preds: list[tuple[str, float]],
    threshold: float,
    source_name: str = "Analisis Citra",
) -> None:
    top_class, top_prob = preds[0]
    group, detail = jelaskan_kelas(top_class)
    is_uncertain = top_prob < threshold
    is_rejected = is_uncertain or (top_class == "Reject")

    if is_uncertain:
        badge_html = '<span class="status-badge bad">&#10005; DITOLAK &middot; TIDAK YAKIN</span>'
        display_group = "Tidak yakin"
        detail_line = f"Kandidat terdekat: {format_tampilan_kelas(top_class)} · di bawah ambang {threshold:.0%}"
    elif top_class == "Reject":
        badge_html = '<span class="status-badge bad">&#10005; DITOLAK &middot; REJECT</span>'
        display_group = "Bukan Botol / Kaleng"
        detail_line = f"Kelas dataset: {top_class} · tidak mendapat poin"
    else:
        pts = POINTS_MAP.get(top_class, 5)
        badge_html = f'<span class="status-badge ok">&#10003; DITERIMA &middot; +{pts} POIN</span>'
        display_group = group if not detail else f"{group} ({detail})"
        detail_line = f"Kelas dataset: {top_class}"

    bars_html = []
    for idx, (cls_name, prob) in enumerate(preds[:3]):
        pct = prob * 100.0
        fill_cls = "prob-fill" if idx == 0 else "prob-fill secondary"
        label = html.escape(format_tampilan_kelas(cls_name))
        width_pct = min(max(pct, 0.0), 100.0)
        bars_html.append(
            f'<div class="prob-item">'
            f'<div class="prob-head">'
            f'<span class="prob-name">{label}</span>'
            f'<span class="prob-pct">{pct:.1f}%</span>'
            f'</div>'
            f'<div class="prob-track">'
            f'<div class="{fill_cls}" style="width: {width_pct:.1f}%"></div>'
            f'</div>'
            f'</div>'
        )

    card_cls = "specimen-card rejected" if is_rejected else "specimen-card"
    card_html = (
        f'<div class="{card_cls}">'
        f'<div class="specimen-meta">{html.escape(source_name)}</div>'
        f'{badge_html}'
        f'<div class="specimen-label">{html.escape(display_group)}</div>'
        f'<div class="specimen-detail">{html.escape(detail_line)}</div>'
        f'<div class="specimen-conf-row">'
        f'<span>Tingkat keyakinan</span>'
        f'<span class="specimen-conf-val">{top_prob:.1%}</span>'
        f'</div>'
        f'<div class="prob-section-title">3 Probabilitas Teratas</div>'
        f'{"".join(bars_html)}'
        f'</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)


def gambar_overlay(
    img_bgr: np.ndarray,
    group_label: str,
    detail: str,
    prob: float,
    uncertain: bool,
) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    banner_h = max(54, int(h * 0.14))
    y0 = max(0, h - banner_h)

    overlay = img_bgr.copy()
    is_bad = uncertain or (group_label == "Kosong")
    bg_color = (45, 45, 165) if is_bad else (60, 120, 20)  # BGR
    cv2.rectangle(overlay, (12, y0 - 8), (w - 12, h - 10), bg_color, thickness=-1)
    cv2.addWeighted(overlay, 0.84, img_bgr, 0.16, 0, img_bgr)
    cv2.rectangle(img_bgr, (12, y0 - 8), (w - 12, h - 10), (220, 240, 230), thickness=1)

    if uncertain:
        text = f"DITOLAK - Tidak yakin ({prob * 100:.0f}%)"
    elif group_label == "Kosong":
        text = f"DITOLAK - Reject ({prob * 100:.0f}%)"
    elif detail and group_label == "Botol":
        text = f"DITERIMA - Botol {detail} ({prob * 100:.0f}%)"
    else:
        text = f"DITERIMA - {group_label} ({prob * 100:.0f}%)"

    font_scale = max(0.52, min(0.95, w / 740.0))
    text_y = h - int(banner_h * 0.34)
    cv2.putText(
        img_bgr,
        text,
        (26, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return img_bgr


def utama() -> None:
    inisialisasi_state_sesi()
    st.markdown(ambil_css_tema(st.session_state.dark_mode), unsafe_allow_html=True)

def render_sidebar(meta: dict[str, Any]) -> RVMConfig:
    """Bangun pengaturan ringkas RVM di sidebar."""
    with st.sidebar:
        st.header("Pengaturan")
        dark_toggle = st.toggle("Mode Malam", value=st.session_state.dark_mode)
        if dark_toggle != st.session_state.dark_mode:
            st.session_state.dark_mode = dark_toggle
            st.rerun()

        threshold = st.slider(
            "Ambang keyakinan",
            min_value=0.30,
            max_value=0.95,
            value=0.55,
            step=0.05,
            help="Prediksi dengan probabilitas di bawah nilai ini akan ditandai sebagai DITOLAK.",
        )

        st.markdown("---")
        if not DEFAULT_MODEL_PATH.exists():
            st.error(
                "Model belum tersedia di `models/model.pt`. "
                "Jalankan `python train.py` terlebih dahulu di terminal."
            )
            st.stop()

        model, class_names, meta = ambil_model_cache()
        rt_state = ambil_state_realtime()
        with rt_state["lock"]:
            rt_state["threshold"] = float(threshold)

        st.subheader("Informasi Model")
        st.markdown(
            f'<div class="sidebar-badge">'
            f'<div>Arsitektur: <span class="sidebar-mono">MobileNetV3-Small</span></div>'
            f'<div>Akurasi validasi: <span class="sidebar-mono">{meta["val_acc"]:.1%}</span></div>'
            f'<div>Perangkat: <span class="sidebar-mono">{meta["device"]}</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        with st.expander("Daftar kelas & poin"):
            for cls_name in class_names:
                pts = POINTS_MAP.get(cls_name, 0)
                pts_txt = f"+{pts} pts" if pts > 0 else "Ditolak"
                st.markdown(f"- `{cls_name}` → {format_tampilan_kelas(cls_name)} (`{pts_txt}`)")

        st.markdown("---")
        if st.button("Reset Counter & Poin", use_container_width=True):
            st.session_state.accepted_count = 0
            st.session_state.rejected_count = 0
            st.session_state.total_points = 0
            st.session_state.seen_keys = set()
            st.rerun()

    st.markdown(buat_html_header(meta["val_acc"]), unsafe_allow_html=True)
    tampilkan_dasbor_bento(meta["val_acc"], len(class_names))

    metrics = muat_metrik()
    nav_items = ["Unggah Gambar", "Kamera", "Tentang Model"]
    nav_cols = st.columns(len(nav_items))
    for col, label in zip(nav_cols, nav_items):
        with col:
            btn_type = "primary" if st.session_state.active_tab == label else "secondary"
            st.button(
                label,
                key=f"nav_{label}",
                type=btn_type,
                use_container_width=True,
                on_click=atur_tab_aktif,
                args=(label,),
            )

    if st.session_state.active_tab == "Unggah Gambar":
        st.markdown(
            '<div class="field-note">Unggah satu atau beberapa gambar botol maupun kaleng '
            '(JPG, PNG, WEBP) untuk diklasifikasikan dan dihitung poinnya.</div>',
            unsafe_allow_html=True,
        )
    with c_ctrl3:
        cooldown_sec = st.slider(
            "Jeda antar tangkapan (detik)",
            min_value=1.0,
            max_value=8.0,
            value=3.0,
            step=0.5,
            disabled=stop_after_one,
            key="auto_cooldown",
        )

        if not uploaded_files:
            st.info("Belum ada gambar yang dipilih. Seret berkas ke area di atas atau klik Browse files.")
        else:
            for idx, uploaded in enumerate(uploaded_files):
                try:
                    pil_img = Image.open(uploaded)
                    pil_img.load()
                except (UnidentifiedImageError, OSError):
                    st.error(f"Gagal membaca gambar `{uploaded.name}`. Pastikan berkas tidak rusak.")
                    continue
                preds = prediksi(model, pil_img, class_names, img_size=meta["img_size"])
                top_cls, top_prob = preds[0]
                scan_key = f"upload:{uploaded.name}:{uploaded.size}"
                catat_pindaian(scan_key, top_cls, top_prob, threshold)

                col_img, col_res = st.columns([1.05, 1.0], gap="large")
                with col_img:
                    st.image(pil_img, caption=uploaded.name, use_container_width=True)
                with col_res:
                    tampilkan_kartu_hasil(preds, threshold, source_name=f"Berkas #{idx + 1} · {uploaded.name}")
                if idx < len(uploaded_files) - 1:
                    st.markdown("---")

    elif st.session_state.active_tab == "Kamera":
        mode_options = ["Ambil Foto", "Realtime (WebRTC)"] if WEBRTC_AVAILABLE else ["Ambil Foto"]
        cam_mode = st.radio("Mode kamera", mode_options, horizontal=True)

        if cam_mode == "Ambil Foto":
            st.markdown(
                '<div class="field-note">Arahkan kamera ke botol atau kaleng lalu tekan tombol ambil foto.</div>',
                unsafe_allow_html=True,
            )
            snap = st.camera_input("Ambil gambar dari kamera perangkat")
            if snap is not None:
                try:
                    snap_img = Image.open(snap)
                    snap_img.load()
                except (UnidentifiedImageError, OSError):
                    st.error("Gagal membaca tangkapan kamera. Silakan coba ambil foto ulang.")
                else:
                    preds = prediksi(model, snap_img, class_names, img_size=meta["img_size"])
                    top_cls, top_prob = preds[0]
                    catat_pindaian(f"snap:{snap.size}:{top_cls}", top_cls, top_prob, threshold)
                    c1, c2 = st.columns([1.0, 1.0], gap="large")
                    with c1:
                        st.image(snap_img, caption="Tangkapan kamera", use_container_width=True)
                    with c2:
                        tampilkan_kartu_hasil(preds, threshold, source_name="Snapshot Kamera")
        else:
            st.markdown(
                '<div class="field-note">Model memproses setiap 3 frame untuk menjaga kelancaran video. '
                'Pastikan izin kamera di browser aktif (localhost atau HTTPS).</div>',
                unsafe_allow_html=True,
            )

            def proses_frame_video(frame: "av.VideoFrame") -> "av.VideoFrame":
                img_bgr = frame.to_ndarray(format="bgr24")
                with rt_state["lock"]:
                    rt_state["frame_count"] += 1
                    should_infer = rt_state["frame_count"] % 3 == 1
                    cur_threshold = rt_state["threshold"]
                    group_label = rt_state["last_group"]
                    detail = rt_state["last_detail"]
                    prob = rt_state["last_prob"]

                if should_infer:
                    rgb_arr = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                    pil_frame = Image.fromarray(rgb_arr)
                    preds = prediksi(model, pil_frame, class_names, img_size=meta["img_size"])
                    top_cls, top_prob = preds[0]
                    grp, dtl = jelaskan_kelas(top_cls)
                    with rt_state["lock"]:
                        rt_state["last_group"] = grp
                        rt_state["last_detail"] = dtl
                        rt_state["last_prob"] = top_prob
                    group_label, detail, prob = grp, dtl, top_prob

                uncertain = prob < cur_threshold
                annotated = gambar_overlay(img_bgr, group_label, detail, prob, uncertain)
                return av.VideoFrame.from_ndarray(annotated, format="bgr24")

            webrtc_streamer(
                key="rimba",
                mode=WebRtcMode.SENDRECV,
                video_frame_callback=proses_frame_video,
                media_stream_constraints={"video": True, "audio": False},
                rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
                async_processing=True,
            )

    elif st.session_state.active_tab == "Tentang Model":
        if metrics is None:
            st.warning("Berkas `models/metrics.json` tidak ditemukan. Jalankan `python train.py` untuk menghasilkan ringkasan evaluasi.")
            return

        macro_f1 = metrics.get("classification_report", {}).get("macro avg", {}).get("f1-score", 0.0)
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        m_col1.metric("Akurasi Validasi", f"{metrics['val_acc']:.1%}")
        m_col2.metric("Macro F1-Score", f"{macro_f1:.1%}")
        m_col3.metric("Data Latih / Validasi", f"{metrics['train_size']} / {metrics['val_size']}")
        m_col4.metric("Epoch & Resolusi", f"{metrics['epochs']} ep · {metrics['img_size']}px")

        st.markdown("---")
        c_left, c_right = st.columns(2, gap="large")

        with c_left:
            st.subheader("Distribusi Dataset per Kelas")
            counts: dict[str, int] = metrics["class_counts"]
            dist_df = pd.DataFrame(
                {
                    "Kelas": [format_tampilan_kelas(k) for k in counts.keys()],
                    "Jumlah Gambar": list(counts.values()),
                }
            ).set_index("Kelas")
            st.bar_chart(dist_df, color="#10B981")

        with c_right:
            st.subheader("Performa per Kelas (Precision, Recall, F1)")
            report_data = metrics.get("classification_report", {})
            perf_rows = []
            for cls_name in metrics["class_names"]:
                cls_rep = report_data.get(cls_name, {})
                perf_rows.append(
                    {
                        "Kelas": format_tampilan_kelas(cls_name),
                        "Precision": round(cls_rep.get("precision", 0.0) * 100, 1),
                        "Recall": round(cls_rep.get("recall", 0.0) * 100, 1),
                        "F1-Score": round(cls_rep.get("f1-score", 0.0) * 100, 1),
                    }
                )
            perf_df = pd.DataFrame(perf_rows).set_index("Kelas")
            st.bar_chart(perf_df)

        st.subheader("Tabel Evaluasi per Kelas")
        st.dataframe(perf_df, use_container_width=True)


def main() -> None:
    inject_styles()

    if not DEFAULT_MODEL_PATH.exists():
        st.error("Model belum ditemukan di `models/model.pt`. Jalankan `python train.py` terlebih dahulu.")
        st.stop()

    model, class_names, meta = get_cached_model()
    bin_state = get_bin_state()
    metrics = load_metrics()
    config = render_sidebar(meta)
    bridge = HardwareBridge()

    render_header(bin_state)

    selected_view = st.segmented_control(
        "Mode",
        options=["Ambil Gambar", "Unggah Gambar", "Riwayat & Model"],
        default="Ambil Gambar",
        key="nav_view",
        label_visibility="collapsed",
        width="stretch",
    )
    active_view = selected_view or "Ambil Gambar"

    if active_view == "Ambil Gambar":
        render_camera_capture_view(model, class_names, meta, config, bin_state, bridge)
    elif active_view == "Unggah Gambar":
        render_upload_view(model, class_names, meta, config, bin_state, bridge)
    else:
        render_history_and_model_view(config, bin_state, metrics)

        with st.expander("Detail Arsitektur & Konfigurasi Pelatihan"):
            st.markdown(
                "- **Arsitektur:** `MobileNetV3-Small` (Pretrained ImageNet1K)\n"
                "- **Optimizer & Scheduler:** `AdamW` (`lr=1e-3`, `weight_decay=1e-4`) + `CosineAnnealingLR`\n"
                "- **Penyeimbang Kelas:** `WeightedRandomSampler` + `CrossEntropyLoss(label_smoothing=0.05)`\n"
                "- **Augmentasi Latih:** `RandomRotation(180°)`, `HorizontalFlip(0.5)`, `VerticalFlip(0.5)`, `ColorJitter`, `RandomResizedCrop`"
            )


if __name__ == "__main__":
    utama()
