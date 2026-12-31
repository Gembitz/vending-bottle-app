"""Rimba RVM — Konsol Web Reverse Vending Machine berbasis Streamlit."""

import io
import json
import platform
import time
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import streamlit as st
from PIL import Image

from camera_engine import AutoCaptureDetector, draw_rvm_overlay
from core import DEFAULT_MODEL_PATH, load_model, predict, predict_bgr
from rvm_logic import (
    BinState,
    HardwareBridge,
    RVMConfig,
    RVMDecision,
    evaluate_item,
    record_transaction,
)
from styles import (
    build_dist_bars_html,
    format_class_display,
    inject_styles,
    render_bin_progress,
    render_decision_panel,
    render_header,
)

METRICS_PATH = Path("models/metrics.json")

st.set_page_config(
    page_title="Rimba RVM — Pemilah Botol & Kaleng",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def get_cached_model():
    return load_model(DEFAULT_MODEL_PATH)


def get_bin_state() -> BinState:
    if "bin_state" not in st.session_state:
        st.session_state["bin_state"] = BinState()
    return st.session_state["bin_state"]


def load_metrics() -> dict[str, Any] | None:
    if not METRICS_PATH.exists():
        return None
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _open_camera(cam_index: int) -> cv2.VideoCapture:
    """Buka kamera lokal dengan backend yang cepat di Windows maupun Linux."""
    if platform.system() == "Windows":
        cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(cam_index)


def _encode_png(rgb_img) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb_img).save(buf, format="PNG")
    return buf.getvalue()


def render_sidebar(meta: dict[str, Any]) -> RVMConfig:
    """Bangun pengaturan ringkas RVM di sidebar."""
    with st.sidebar:
        st.subheader("Pengaturan Mesin")

        threshold = st.slider(
            "Ambang keyakinan",
            min_value=0.30,
            max_value=0.95,
            value=0.55,
            step=0.05,
            help="Prediksi di bawah nilai ini otomatis ditolak.",
        )

        with st.expander("Aturan Poin & Kapasitas", expanded=False):
            pts_small = st.number_input("Botol kecil (<= 50 cl)", min_value=1, max_value=100, value=10, step=5)
            pts_large = st.number_input("Botol besar (>= 100 cl)", min_value=1, max_value=100, value=20, step=5)
            pts_can = st.number_input("Kaleng", min_value=1, max_value=100, value=15, step=5)
            bin_cap = st.number_input("Kapasitas per bin", min_value=5, max_value=500, value=50, step=5)

        if st.button("Reset Poin & Log", use_container_width=True):
            st.session_state["bin_state"] = BinState()
            st.session_state.pop("last_auto_capture", None)
            st.toast("Sesi dan kompartemen direset.")
            st.rerun()

        st.markdown(
            f'<div class="sidebar-model-line">MobileNetV3-Small &middot; Akurasi {meta["val_acc"]:.1%}</div>',
            unsafe_allow_html=True,
        )

    return RVMConfig(
        confidence_threshold=float(threshold),
        points_small_bottle=int(pts_small),
        points_large_bottle=int(pts_large),
        points_can=int(pts_can),
        bin_capacity=int(bin_cap),
    )


def render_manual_capture(
    model,
    class_names: list[str],
    img_size: int,
    config: RVMConfig,
    bin_state: BinState,
    bridge: HardwareBridge,
) -> None:
    """Mode ambil gambar manual melalui kamera browser."""
    snap = st.camera_input("Arahkan botol atau kaleng, lalu klik ambil foto", key="manual_cam_input")
    if snap is None:
        st.info("Klik tombol kamera di atas untuk mengambil foto secara manual.")
        return

    snap_img = Image.open(snap)
    preds = predict(model, snap_img, class_names, img_size=img_size)
    decision = evaluate_item(preds, config)

    col_img, col_res = st.columns([1.0, 1.1], gap="large")
    with col_img:
        st.image(snap_img, caption="Hasil foto manual", width="stretch")
    with col_res:
        render_decision_panel(preds, decision)
        if st.button("Catat ke Riwayat RVM", key="save_manual_capture", use_container_width=True):
            entry = record_transaction(bin_state, decision, source="Foto Manual", bridge=bridge)
            st.toast(entry["Keterangan"])
            st.rerun()


def render_auto_capture(
    model,
    class_names: list[str],
    img_size: int,
    config: RVMConfig,
    bin_state: BinState,
    bridge: HardwareBridge,
) -> None:
    """Mode tangkap otomatis ketika kamera mendeteksi botol atau kaleng."""
    c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([1.0, 1.3, 1.2], gap="medium")
    with c_ctrl1:
        cam_idx = int(st.selectbox("Kamera", options=[0, 1, 2], index=0, key="auto_cam_idx"))
    with c_ctrl2:
        stop_after_one = st.checkbox(
            "Berhenti setelah 1 objek tertangkap",
            value=True,
            key="auto_stop_once",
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

    is_scanning = bool(st.session_state.get("auto_scanning", False))
    b_col1, b_col2 = st.columns([1.0, 1.0])
    with b_col1:
        if st.button(
            "Mulai Pindai Otomatis",
            disabled=is_scanning,
            use_container_width=True,
            key="btn_start_auto",
        ):
            st.session_state["auto_scanning"] = True
            st.rerun()
    with b_col2:
        if st.button(
            "Hentikan Pindai",
            disabled=not is_scanning,
            use_container_width=True,
            key="btn_stop_auto",
        ):
            st.session_state["auto_scanning"] = False
            st.rerun()

    if is_scanning:
        preview_slot = st.empty()
        status_slot = st.empty()
        cap = _open_camera(cam_idx)

        if not cap.isOpened():
            cap.release()
            st.session_state["auto_scanning"] = False
            st.error(
                f"Kamera indeks {cam_idx} tidak dapat dibuka. Pastikan kamera terhubung, "
                "tidak dipakai aplikasi lain, atau gunakan mode **Manual**."
            )
        else:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            detector = AutoCaptureDetector(
                predict_fn=lambda bgr: predict_bgr(model, bgr, class_names, img_size=img_size),
                confirm_frames=2,
                cooldown_sec=float(cooldown_sec),
            )
            last_infer_ts = 0.0
            last_event = None
            captured_once = False

            try:
                while st.session_state.get("auto_scanning", False):
                    ok, frame_bgr = cap.read()
                    if not ok or frame_bgr is None:
                        status_slot.warning("Gagal membaca frame dari kamera.")
                        break

                    now = time.monotonic()
                    if (now - last_infer_ts) >= 0.30:
                        last_infer_ts = now
                        last_event = detector.process_frame(frame_bgr, config, now_ts=now)

                        if last_event.triggered and last_event.captured_rgb is not None:
                            png_bytes = _encode_png(last_event.captured_rgb)
                            st.session_state["last_auto_capture"] = {
                                "image_bytes": png_bytes,
                                "preds": last_event.preds,
                                "decision": last_event.decision,
                            }
                            record_transaction(
                                bin_state,
                                last_event.decision,
                                source="Tangkap Otomatis",
                                bridge=bridge,
                            )
                            st.toast(
                                f"Tertangkap otomatis: {last_event.decision.category} (+{last_event.decision.points_awarded} poin)"
                            )
                            if stop_after_one:
                                st.session_state["auto_scanning"] = False
                                captured_once = True
                                break

                    overlay_frame = draw_rvm_overlay(
                        frame_bgr,
                        last_event.decision if last_event else None,
                        last_event.status_text if last_event else "Menyiapkan kamera...",
                    )
                    preview_slot.image(overlay_frame, channels="BGR", width="stretch")
                    if last_event:
                        status_slot.caption(last_event.status_text)
                    time.sleep(0.03)
            finally:
                cap.release()

            if captured_once:
                st.rerun()

    last_capture = st.session_state.get("last_auto_capture")
    if last_capture is not None:
        st.divider()
        st.subheader("Foto Terakhir yang Tertangkap Otomatis")
        col_img, col_res = st.columns([1.0, 1.1], gap="large")
        with col_img:
            st.image(last_capture["image_bytes"], caption="Tangkapan otomatis saat objek terdeteksi", width="stretch")
        with col_res:
            render_decision_panel(last_capture["preds"], last_capture["decision"])
            st.download_button(
                label="Unduh Foto Tangkapan",
                data=last_capture["image_bytes"],
                file_name="tangkapan_rvm.png",
                mime="image/png",
                use_container_width=True,
            )
    elif not is_scanning:
        st.info(
            "Klik **Mulai Pindai Otomatis**, lalu arahkan botol atau kaleng ke kamera. "
            "Gambar akan diambil dan dicatat otomatis begitu objek dikenali."
        )


def render_camera_capture_view(
    model,
    class_names: list[str],
    meta: dict[str, Any],
    config: RVMConfig,
    bin_state: BinState,
    bridge: HardwareBridge,
) -> None:
    """Tampilan kamera dengan pilihan ambil foto manual atau tangkap otomatis."""
    capture_mode = st.radio(
        "Mode pengambilan gambar",
        options=["Manual", "Otomatis (Saat Terdeteksi)"],
        horizontal=True,
        key="capture_mode",
        label_visibility="collapsed",
    )

    if capture_mode == "Manual":
        render_manual_capture(model, class_names, meta["img_size"], config, bin_state, bridge)
    else:
        render_auto_capture(model, class_names, meta["img_size"], config, bin_state, bridge)


def render_upload_view(
    model,
    class_names: list[str],
    meta: dict[str, Any],
    config: RVMConfig,
    bin_state: BinState,
    bridge: HardwareBridge,
) -> None:
    """Tampilan klasifikasi dari unggahan gambar."""
    uploaded_files = st.file_uploader(
        "Pilih foto botol atau kaleng (JPG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
    )

    if not uploaded_files:
        st.info("Unggah satu atau beberapa gambar untuk menguji klasifikasi.")
        return

    evaluated: list[tuple[str, Image.Image, list[tuple[str, float]], RVMDecision]] = []
    for uploaded in uploaded_files:
        pil_img = Image.open(uploaded)
        preds = predict(model, pil_img, class_names, img_size=meta["img_size"])
        decision = evaluate_item(preds, config)
        evaluated.append((uploaded.name, pil_img, preds, decision))

    if len(evaluated) > 1:
        if st.button("Catat Semua ke Riwayat", key="batch_save"):
            for name, _, _, decision in evaluated:
                record_transaction(bin_state, decision, source=name, bridge=bridge)
            st.toast(f"{len(evaluated)} item dicatat ke riwayat.")
            st.rerun()

    for idx, (name, pil_img, preds, decision) in enumerate(evaluated):
        col_img, col_res = st.columns([1.0, 1.1], gap="large")
        with col_img:
            st.image(pil_img, caption=name, width="stretch")
        with col_res:
            render_decision_panel(preds, decision)
            if st.button("Catat ke Riwayat", key=f"save_up_{idx}_{name}", use_container_width=True):
                entry = record_transaction(bin_state, decision, source=name, bridge=bridge)
                st.toast(entry["Keterangan"])
                st.rerun()
        if idx < len(evaluated) - 1:
            st.divider()


def render_history_and_model_view(
    config: RVMConfig,
    bin_state: BinState,
    metrics: dict[str, Any] | None,
) -> None:
    """Tampilan kapasitas bin, riwayat transaksi, dan ringkasan model."""
    st.subheader("Kapasitas Kompartemen")
    c_bin1, c_bin2, c_bin3 = st.columns(3, gap="medium")
    with c_bin1:
        render_bin_progress("Botol Plastik", bin_state.plastic_count, config.bin_capacity)
    with c_bin2:
        render_bin_progress("Kaleng Logam", bin_state.metal_count, config.bin_capacity)
    with c_bin3:
        render_bin_progress("Ditolak", bin_state.rejected_count, config.bin_capacity, is_warn=True)

    st.subheader("Riwayat Transaksi")
    if not bin_state.transactions:
        st.info("Belum ada transaksi tercatat pada sesi ini.")
    else:
        clean_rows = [
            {
                "Waktu": row["Waktu"],
                "Sumber": row["Sumber"],
                "Status": row["Status"],
                "Kategori": row["Kategori"],
                "Detail": row["Detail"],
                "Keyakinan": row["Keyakinan"],
                "Poin": row["Poin"],
            }
            for row in bin_state.transactions
        ]
        tx_df = pd.DataFrame(clean_rows)
        st.dataframe(tx_df, width="stretch", hide_index=True)

        c_act1, c_act2 = st.columns([1.0, 1.0])
        with c_act1:
            st.download_button(
                label="Unduh Riwayat (CSV)",
                data=tx_df.to_csv(index=False).encode("utf-8"),
                file_name="riwayat_rvm.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with c_act2:
            if st.button("Kosongkan Riwayat & Bin", use_container_width=True):
                st.session_state["bin_state"] = BinState()
                st.session_state.pop("last_auto_capture", None)
                st.rerun()

    if metrics is not None:
        st.divider()
        st.subheader("Performa Model")
        m1, m2, m3 = st.columns(3)
        m1.metric("Akurasi Validasi", f"{metrics['val_acc']:.1%}")
        m2.metric("Data Latih / Uji", f"{metrics['train_size']} / {metrics['val_size']}")
        m3.metric("Epoch", f"{metrics['epochs']}")

        with st.expander("Distribusi Dataset & Confusion Matrix"):
            st.markdown(build_dist_bars_html(metrics["class_counts"]), unsafe_allow_html=True)

            cm_df = pd.DataFrame(
                metrics["confusion_matrix"],
                index=[format_class_display(c) for c in metrics["class_names"]],
                columns=[format_class_display(c) for c in metrics["class_names"]],
            )
            st.dataframe(cm_df, width="stretch")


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


if __name__ == "__main__":
    main()
