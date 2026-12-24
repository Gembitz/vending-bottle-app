# Rimba Vision — Pengenal Botol & Kaleng

Aplikasi web berbasis **Streamlit** dan **PyTorch (MobileNetV3-Small)** untuk mengenali botol (berbagai ukuran) dan kaleng dari gambar yang diunggah maupun kamera perangkat secara waktu nyata.

## Instalasi

```bash
pip install -r requirements.txt
```

> **Catatan:** Pada lingkungan normal, jalankan `pip install -r requirements.txt` seperti biasa. Folder `.pydeps/` pada mesin pengembangan lokal hanya digunakan sebagai workaround karena ruang disk drive `C:` penuh.

## Melatih Model

Pastikan folder `dataset/` tersedia di direktori proyek, lalu jalankan:

```bash
python train.py
```

Proses ini akan menyimpan bobot terbaik ke `models/model.pt` dan ringkasan evaluasi ke `models/metrics.json`.

## Menjalankan Aplikasi Web

```bash
streamlit run app.py
```

> **Catatan Kamera Realtime:** Fitur WebRTC pada tab **Kamera Realtime** membutuhkan konteks aman (`http://localhost` atau `https://`) serta izin akses kamera pada browser. Jika jaringan/browser membatasi WebRTC, gunakan opsi **Kamera tidak jalan? Ambil foto** di tab yang sama.
