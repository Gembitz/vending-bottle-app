---
name: streamlit-rvm-ui
description: >-
  Use when modifying the Streamlit RVM interface (app.py, styles.py, camera_engine.py),
  adjusting manual/auto-capture camera modes, or updating the forest-green responsive layout.
---

# Streamlit RVM UI & Camera Capture

Maintains the responsive forest-green RVM interface with manual (`st.camera_input`) and automatic OpenCV (`AutoCaptureDetector`) image capture.

## Key Rules

- **No live WebRTC streaming:** camera capture uses either manual browser capture (`st.camera_input`) or local OpenCV auto-capture (`cv2.VideoCapture` + `AutoCaptureDetector`).
- **Keep HTML free of leading indentation and blank lines:** always pass multi-line HTML through `clean_html()` in `styles.py` so Streamlit's Markdown parser never turns `<div>` elements into raw code blocks.
- **Keep the UI restrained and non-slop:** use the forest-green palette in `styles.py`, tabular numerals for metrics, and concise Indonesian copy.

## Verification

1. Run all unit tests:
   `python -m unittest discover -s tests -v`
2. Start the app headlessly and verify HTTP 200 on `http://localhost:8501`:
   `streamlit run app.py --server.headless true`
3. Run `AppTest` across views (`Ambil Gambar`, `Unggah Gambar`, `Riwayat & Model`) to confirm zero exceptions.
