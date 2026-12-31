# Rimba RVM — Pemilah Botol & Kaleng

Aplikasi web berbasis **Streamlit** dan **PyTorch (MobileNetV3-Small)** untuk mengenali botol dan kaleng dari kamera (manual atau tangkap otomatis saat terdeteksi) serta unggahan gambar, dirancang siap dikembangkan untuk **Reverse Vending Machine (RVM)** saat magang.

## Struktur Proyek

- `core.py` — Arsitektur model `MobileNetV3-Small` serta inferensi gambar unggahan (`predict`) dan frame OpenCV (`predict_bgr`).
- `camera_engine.py` — Detektor tangkap otomatis (`AutoCaptureDetector`) dengan konfirmasi beruntun dan jeda (*cooldown*), serta overlay status (`draw_rvm_overlay`).
- `rvm_logic.py` — Aturan pemilahan (`evaluate_item`), perhitungan poin (`RVMConfig`), status kompartemen (`BinState`), serta `HardwareBridge` sebagai titik sambungan ke Arduino/ESP32/Raspberry Pi.
- `styles.py` — Tema hijau hutan responsif dan komponen panel keputusan.
- `app.py` — Antarmuka utama dengan 3 mode: **Ambil Gambar** (Manual & Otomatis), **Unggah Gambar**, dan **Riwayat & Model**.
- `train.py` — Skrip pelatihan model dari folder `dataset/` ke `models/model.pt` dan `models/metrics.json`.
- `.agents/skills/` — Skill proyek (`rvm-hardware-integration`, `rvm-model-training`, `streamlit-rvm-ui`).

## Instalasi & Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Pengujian & Pelatihan Ulang

```bash
python -m unittest discover -s tests -v
python -u train.py
```

## Integrasi Hardware saat Magang

1. Buka `rvm_logic.py` dan isi `HardwareBridge.send_command()` sesuai kontroler fisik (`pyserial` untuk Arduino/ESP32, GPIO untuk Raspberry Pi, atau HTTP/MQTT).
2. Sesuaikan perintah aktuator (`GATE_PLASTIC`, `GATE_METAL`, `GATE_REJECT`) dan aturan poin pada `RVMConfig`.
3. Mode **Otomatis (Saat Terdeteksi)** menggunakan `cv2.VideoCapture` sehingga langsung siap dipakai dengan kamera USB di dalam boks fisik RVM.
