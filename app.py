"""Rimba Vision — Aplikasi Web Streamlit untuk Pengenalan Botol & Kaleng."""

import html
import json
import sys
import threading
from pathlib import Path
from typing import Any

_DEPS = Path(__file__).resolve().parent / ".pydeps"
if _DEPS.is_dir() and str(_DEPS) not in sys.path:
    sys.path.insert(0, str(_DEPS))

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

try:
    import av
    from streamlit_webrtc import WebRtcMode, webrtc_streamer

    WEBRTC_AVAILABLE = True
except ImportError:
    av = None
    WebRtcMode = None
    webrtc_streamer = None
    WEBRTC_AVAILABLE = False

from core import DEFAULT_MODEL_PATH, describe, load_model, predict

METRICS_PATH = Path("models/metrics.json")

st.set_page_config(
    page_title="Rimba Vision — Pengenal Botol & Kaleng",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,700&family=JetBrains+Mono:wght@400;600&family=Work+Sans:wght@400;500;600&display=swap');

:root {
  --forest: #1F3A2B;
  --pine: #2F5D3A;
  --moss: #5B7B3A;
  --sage: #A3B18A;
  --lichen: #DAD7C3;
  --paper: #F3F0E6;
  --cream: #FAF8F2;
  --bark: #6B4F3A;
  --ink: #1E2B21;
}

html, body, [class*="css"] {
  font-family: 'Work Sans', sans-serif;
  color: var(--ink);
}

.stApp {
  background-color: var(--paper);
}

/* Sembunyikan menu dan footer bawaan */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {
  background: transparent;
}

.block-container {
  padding-top: 1.5rem;
  padding-bottom: 3rem;
  max-width: 1180px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
  background-color: #E4E7D6;
  border-right: 1px solid var(--lichen);
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
  font-family: 'Fraunces', serif;
  color: var(--forest);
}

/* Header Herbarium / Rimba */
.rimba-banner {
  position: relative;
  background-color: var(--forest);
  color: var(--paper);
  padding: 2rem 2.25rem 1.85rem 2.25rem;
  border-radius: 6px;
  border: 1px solid #15281D;
  border-bottom: 4px solid var(--moss);
  margin-bottom: 1.5rem;
  overflow: hidden;
}

.rimba-banner svg.contour-bg {
  position: absolute;
  right: -20px;
  top: -15px;
  width: 340px;
  height: 220px;
  opacity: 0.14;
  pointer-events: none;
}

.rimba-kicker {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--sage);
  margin-bottom: 0.45rem;
}

.rimba-title {
  font-family: 'Fraunces', serif;
  font-weight: 700;
  font-size: 2.35rem;
  line-height: 1.12;
  margin: 0 0 0.5rem 0;
  color: #F7F5EE;
}

.rimba-subtitle {
  font-size: 0.98rem;
  line-height: 1.5;
  color: #D9E2D2;
  max-width: 680px;
  margin: 0;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 0.35rem;
  border-bottom: 1px solid var(--lichen);
  padding-bottom: 0.2rem;
}

.stTabs [data-baseweb="tab"] {
  font-family: 'Work Sans', sans-serif;
  font-weight: 600;
  font-size: 0.92rem;
  color: var(--pine);
  background-color: transparent;
  border-radius: 4px 4px 0 0;
  padding: 0.55rem 1.1rem;
  border: 1px solid transparent;
}

.stTabs [aria-selected="true"] {
  background-color: var(--cream) !important;
  color: var(--forest) !important;
  border: 1px solid var(--lichen) !important;
  border-bottom: 2px solid var(--pine) !important;
}

/* File uploader & buttons */
[data-testid="stFileUploaderDropzone"] {
  background-color: var(--cream);
  border: 1.5px dashed var(--pine);
  border-radius: 6px;
}

.stButton > button {
  background-color: var(--pine);
  color: #F7F5EE;
  border: 1px solid var(--forest);
  border-radius: 4px;
  font-weight: 500;
}

.stButton > button:hover {
  background-color: var(--forest);
  color: #FFFFFF;
}

/* Kartu Label Spesimen */
.specimen-card {
  background-color: var(--cream);
  border: 1px solid var(--pine);
  border-left: 5px solid var(--bark);
  border-radius: 4px;
  padding: 1.25rem 1.4rem;
  margin-bottom: 1rem;
}

.specimen-card.uncertain {
  border-left-color: #8D866F;
}

.specimen-meta {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--bark);
  margin-bottom: 0.35rem;
}

.specimen-label {
  font-family: 'Fraunces', serif;
  font-size: 2rem;
  font-weight: 700;
  line-height: 1.15;
  color: var(--forest);
  margin: 0;
}

.specimen-detail {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.88rem;
  color: var(--pine);
  margin-top: 0.35rem;
  padding-bottom: 0.75rem;
  border-bottom: 1px solid var(--lichen);
}

.specimen-conf-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  margin-top: 0.75rem;
  margin-bottom: 0.65rem;
  font-size: 0.88rem;
}

.specimen-conf-val {
  font-family: 'JetBrains Mono', monospace;
  font-weight: 600;
  font-size: 1rem;
  color: var(--forest);
}

.prob-section-title {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.7rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #4A5A4E;
  margin: 0.65rem 0 0.45rem 0;
}

.prob-item {
  margin-bottom: 0.45rem;
}

.prob-head {
  display: flex;
  justify-content: space-between;
  font-size: 0.82rem;
  margin-bottom: 0.18rem;
}

.prob-name {
  font-weight: 500;
  color: var(--ink);
}

.prob-pct {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.78rem;
  color: var(--pine);
}

.prob-track {
  width: 100%;
  height: 8px;
  background-color: #E4E7D6;
  border-radius: 3px;
  overflow: hidden;
}

.prob-fill {
  height: 100%;
  background-color: var(--moss);
  border-radius: 3px;
}

.prob-fill.secondary {
  background-color: var(--sage);
}

.field-note {
  background-color: #E8ECDC;
  border-left: 3px solid var(--pine);
  padding: 0.85rem 1.05rem;
  border-radius: 3px;
  font-size: 0.9rem;
  color: var(--ink);
  margin: 0.75rem 0 1.1rem 0;
}

.sidebar-badge {
  background-color: var(--cream);
  border: 1px solid var(--lichen);
  border-left: 3px solid var(--pine);
  padding: 0.65rem 0.8rem;
  border-radius: 4px;
  font-size: 0.84rem;
  margin-bottom: 0.75rem;
}

.sidebar-mono {
  font-family: 'JetBrains Mono', monospace;
  color: var(--forest);
  font-weight: 600;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

HEADER_HTML = """
<div class="rimba-banner">
  <svg class="contour-bg" viewBox="0 0 320 220" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
    <path d="M40 200 C95 140, 155 150, 220 90 C255 58, 285 30, 315 15" stroke="#A3B18A" stroke-width="1.5"/>
    <path d="M60 215 C115 160, 175 165, 240 110 C275 80, 300 55, 325 45" stroke="#A3B18A" stroke-width="1.2"/>
    <path d="M90 225 C140 180, 200 185, 265 130 C295 105, 310 85, 330 75" stroke="#A3B18A" stroke-width="1.0"/>
    <path d="M180 180 C165 120, 210 65, 275 45 C260 105, 225 155, 180 180 Z" stroke="#DAD7C3" stroke-width="1.4"/>
    <path d="M180 180 L250 78" stroke="#DAD7C3" stroke-width="1.0"/>
  </svg>
  <div class="rimba-kicker">SISTEM CERDAS &middot; COMPUTER VISION</div>
  <h1 class="rimba-title">Rimba Vision</h1>
  <p class="rimba-subtitle">
    Klasifikasi kemasan botol dan kaleng berbasis visi komputer melalui unggahan foto maupun tangkapan kamera waktu nyata.
  </p>
</div>
"""


@st.cache_resource
def get_cached_model():
    return load_model(DEFAULT_MODEL_PATH)


@st.cache_resource
def get_realtime_state() -> dict[str, Any]:
    return {
        "lock": threading.Lock(),
        "threshold": 0.55,
        "frame_count": 0,
        "last_group": "Menunggu frame...",
        "last_detail": "",
        "last_prob": 0.0,
    }


def load_metrics() -> dict[str, Any] | None:
    if not METRICS_PATH.exists():
        return None
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def format_class_display(class_name: str) -> str:
    group, detail = describe(class_name)
    if class_name.startswith("Bottle_") and detail:
        return f"{group} ({detail})"
    if class_name == "Can":
        return "Kaleng"
    if class_name == "Reject":
        return "Kosong (Reject)"
    return class_name


def render_specimen_card(
    preds: list[tuple[str, float]],
    threshold: float,
    source_name: str = "Analisis Citra",
) -> None:
    top_class, top_prob = preds[0]
    group, detail = describe(top_class)
    is_uncertain = top_prob < threshold

    display_group = "Tidak yakin" if is_uncertain else group
    if is_uncertain:
        detail_line = f"Kandidat terdekat: {format_class_display(top_class)} · di bawah ambang {threshold:.0%}"
    elif detail:
        detail_line = f"Kelas dataset: {top_class} · {detail}"
    else:
        detail_line = f"Kelas dataset: {top_class}"

    bars_html = []
    for idx, (cls_name, prob) in enumerate(preds[:3]):
        pct = prob * 100.0
        fill_cls = "prob-fill" if idx == 0 else "prob-fill secondary"
        label = html.escape(format_class_display(cls_name))
        bars_html.append(
            f"""
            <div class="prob-item">
              <div class="prob-head">
                <span class="prob-name">{label}</span>
                <span class="prob-pct">{pct:.1f}%</span>
              </div>
              <div class="prob-track">
                <div class="{fill_cls}" style="width: {min(max(pct, 0.0), 100.0):.1f}%"></div>
              </div>
            </div>
            """
        )

    card_cls = "specimen-card uncertain" if is_uncertain else "specimen-card"
    card_html = f"""
    <div class="{card_cls}">
      <div class="specimen-meta">{html.escape(source_name)}</div>
      <div class="specimen-label">{html.escape(display_group)}</div>
      <div class="specimen-detail">{html.escape(detail_line)}</div>
      <div class="specimen-conf-row">
        <span>Tingkat keyakinan</span>
        <span class="specimen-conf-val">{top_prob:.1%}</span>
      </div>
      <div class="prob-section-title">3 Probabilitas Teratas</div>
      {''.join(bars_html)}
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)


def draw_overlay(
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
    bg_color = (43, 58, 31) if not uncertain else (58, 79, 107)  # BGR
    cv2.rectangle(overlay, (12, y0 - 8), (w - 12, h - 10), bg_color, thickness=-1)
    cv2.addWeighted(overlay, 0.82, img_bgr, 0.18, 0, img_bgr)
    cv2.rectangle(img_bgr, (12, y0 - 8), (w - 12, h - 10), (138, 177, 163), thickness=1)

    if uncertain:
        text = f"Tidak yakin ({prob * 100:.0f}%)"
    elif detail and group_label == "Botol":
        text = f"Botol {detail} | {prob * 100:.0f}%"
    else:
        text = f"{group_label} | {prob * 100:.0f}%"

    font_scale = max(0.55, min(1.0, w / 720.0))
    text_y = h - int(banner_h * 0.34)
    cv2.putText(
        img_bgr,
        text,
        (26, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (243, 240, 230),
        2,
        cv2.LINE_AA,
    )
    return img_bgr


def main() -> None:
    st.markdown(HEADER_HTML, unsafe_allow_html=True)

    if not DEFAULT_MODEL_PATH.exists():
        st.error(
            "Model belum tersedia di `models/model.pt`. "
            "Jalankan `python train.py` terlebih dahulu di terminal untuk melatih model dari folder `dataset/`."
        )
        st.stop()

    model, class_names, meta = get_cached_model()
    rt_state = get_realtime_state()
    metrics = load_metrics()

    with st.sidebar:
        st.header("Pengaturan Klasifikasi")
        threshold = st.slider(
            "Ambang keyakinan",
            min_value=0.30,
            max_value=0.95,
            value=0.55,
            step=0.05,
            help="Prediksi dengan probabilitas di bawah nilai ini akan ditandai sebagai 'Tidak yakin'.",
        )
        with rt_state["lock"]:
            rt_state["threshold"] = float(threshold)

        st.markdown("---")
        st.subheader("Informasi Model")
        st.markdown(
            f"""
            <div class="sidebar-badge">
              <div>Arsitektur: <span class="sidebar-mono">MobileNetV3-Small</span></div>
              <div>Akurasi validasi: <span class="sidebar-mono">{meta['val_acc']:.1%}</span></div>
              <div>Perangkat inferensi: <span class="sidebar-mono">{meta['device']}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption("Daftar kelas yang dikenali:")
        for cls_name in class_names:
            st.markdown(f"- `{cls_name}` → {format_class_display(cls_name)}")

    tab_upload, tab_camera, tab_about = st.tabs(
        ["Unggah Gambar", "Kamera Realtime", "Tentang Model"]
    )

    with tab_upload:
        st.markdown(
            '<div class="field-note">Unggah satu atau beberapa gambar botol maupun kaleng '
            '(JPG, PNG, WEBP) untuk diklasifikasikan secara langsung.</div>',
            unsafe_allow_html=True,
        )
        uploaded_files = st.file_uploader(
            "Pilih berkas gambar",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
        )

        if not uploaded_files:
            st.info("Belum ada gambar yang dipilih. Seret berkas ke area di atas atau klik Browse files.")
        else:
            for idx, uploaded in enumerate(uploaded_files):
                pil_img = Image.open(uploaded)
                preds = predict(model, pil_img, class_names, img_size=meta["img_size"])
                col_img, col_res = st.columns([1.05, 1.0], gap="large")
                with col_img:
                    st.image(pil_img, caption=uploaded.name, use_container_width=True)
                with col_res:
                    render_specimen_card(preds, threshold, source_name=f"Berkas #{idx + 1} · {uploaded.name}")
                if idx < len(uploaded_files) - 1:
                    st.markdown("---")

    with tab_camera:
        if WEBRTC_AVAILABLE:
            st.markdown(
                '<div class="field-note">Arahkan kamera perangkat ke objek botol atau kaleng. '
                'Model memproses setiap 3 frame untuk menjaga kelancaran tampilan. '
                'Pastikan izin kamera di browser aktif (berjalan pada localhost atau HTTPS).</div>',
                unsafe_allow_html=True,
            )

            def video_frame_callback(frame: "av.VideoFrame") -> "av.VideoFrame":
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
                    preds = predict(model, pil_frame, class_names, img_size=meta["img_size"])
                    top_cls, top_prob = preds[0]
                    grp, dtl = describe(top_cls)
                    with rt_state["lock"]:
                        rt_state["last_group"] = grp
                        rt_state["last_detail"] = dtl
                        rt_state["last_prob"] = top_prob
                    group_label, detail, prob = grp, dtl, top_prob

                uncertain = prob < cur_threshold
                annotated = draw_overlay(img_bgr, group_label, detail, prob, uncertain)
                return av.VideoFrame.from_ndarray(annotated, format="bgr24")

            webrtc_streamer(
                key="rimba",
                mode=WebRtcMode.SENDRECV,
                video_frame_callback=video_frame_callback,
                media_stream_constraints={"video": True, "audio": False},
                rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
                async_processing=True,
            )

            with st.expander("Kamera tidak jalan? Ambil foto"):
                snap = st.camera_input("Ambil gambar dari kamera perangkat")
                if snap is not None:
                    snap_img = Image.open(snap)
                    preds = predict(model, snap_img, class_names, img_size=meta["img_size"])
                    c1, c2 = st.columns([1.0, 1.0], gap="large")
                    with c1:
                        st.image(snap_img, caption="Tangkapan kamera", use_container_width=True)
                    with c2:
                        render_specimen_card(preds, threshold, source_name="Snapshot Kamera")
        else:
            st.warning(
                "Paket streamlit-webrtc belum terpasang — mode realtime nonaktif, gunakan ambil foto di bawah."
            )
            snap = st.camera_input("Ambil gambar dari kamera perangkat")
            if snap is not None:
                snap_img = Image.open(snap)
                preds = predict(model, snap_img, class_names, img_size=meta["img_size"])
                c1, c2 = st.columns([1.0, 1.0], gap="large")
                with c1:
                    st.image(snap_img, caption="Tangkapan kamera", use_container_width=True)
                with c2:
                    render_specimen_card(preds, threshold, source_name="Snapshot Kamera")

    with tab_about:
        st.markdown(
            '<div class="field-note"><strong>Catatan Lapangan:</strong> Foto pada dataset pelatihan '
            'diambil di dalam kotak latar putih dengan objek menghadap menyamping atau tegak. '
            'Hasil terbaik diperoleh jika objek diletakkan di tengah bingkai dengan latar polos terang.</div>',
            unsafe_allow_html=True,
        )

        if metrics is None:
            st.warning("Berkas `models/metrics.json` tidak ditemukan. Jalankan `python train.py` untuk menghasilkan ringkasan evaluasi.")
            return

        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("Akurasi Validasi Terbaik", f"{metrics['val_acc']:.1%}")
        m_col2.metric("Data Latih / Validasi", f"{metrics['train_size']} / {metrics['val_size']}")
        m_col3.metric("Jumlah Epoch", f"{metrics['epochs']}")

        st.subheader("Distribusi Dataset per Kelas")
        counts: dict[str, int] = metrics["class_counts"]
        max_count = max(counts.values()) if counts else 1
        dist_rows = []
        for cls_name, cnt in counts.items():
            width_pct = (cnt / max_count) * 100.0
            dist_rows.append(
                f"""
                <div class="prob-item">
                  <div class="prob-head">
                    <span class="prob-name">{html.escape(cls_name)} ({html.escape(format_class_display(cls_name))})</span>
                    <span class="prob-pct">{cnt} gambar</span>
                  </div>
                  <div class="prob-track">
                    <div class="prob-fill" style="width: {width_pct:.1f}%"></div>
                  </div>
                </div>
                """
            )
        st.markdown("".join(dist_rows), unsafe_allow_html=True)

        st.subheader("Confusion Matrix (Data Validasi)")
        cm_df = pd.DataFrame(
            metrics["confusion_matrix"],
            index=metrics["class_names"],
            columns=metrics["class_names"],
        )
        st.dataframe(cm_df, use_container_width=True)


if __name__ == "__main__":
    main()
