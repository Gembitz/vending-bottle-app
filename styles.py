"""Gaya visual hijau hutan yang bersih, responsif, dan bebas elemen berlebih."""

import html

import streamlit as st

from core import describe
from rvm_logic import BinState, RVMDecision

RVM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
  --pine-deep: #14281D;
  --spruce: #244D34;
  --fern: #3D7A4F;
  --sage-line: #C9D7CA;
  --moss-wash: #E6EDE7;
  --canvas: #F6F8F5;
  --surface: #FFFFFF;
  --ochre: #9A5B13;
  --ochre-bg: #FCF4EC;
  --ink: #14281D;
  --ink-muted: #4A6353;
}

html, body, [class*="css"] {
  font-family: 'Plus Jakarta Sans', system-ui, -apple-system, sans-serif;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
}

.stApp {
  background-color: var(--canvas);
}

#MainMenu, footer {
  visibility: hidden;
}

header[data-testid="stHeader"] {
  background: transparent;
}

.block-container {
  padding-top: 1rem;
  padding-bottom: 2.5rem;
  max-width: 1120px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
  background-color: var(--moss-wash);
  border-right: 1px solid var(--sage-line);
}

section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
  color: var(--pine-deep);
  font-weight: 700;
  font-size: 1.02rem;
}

/* Header ringkas satu baris */
.rvm-header {
  background-color: var(--pine-deep);
  color: #F6F8F5;
  border-radius: 8px;
  padding: 0.95rem 1.35rem;
  margin-bottom: 1rem;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 1rem;
  border-bottom: 3px solid var(--fern);
}

.rvm-brand-title {
  font-size: 1.35rem;
  font-weight: 700;
  line-height: 1.2;
  margin: 0;
  color: #FFFFFF;
}

.rvm-brand-sub {
  font-size: 0.86rem;
  color: #C2D4C6;
  margin: 0.15rem 0 0 0;
}

.rvm-counters {
  display: flex;
  align-items: center;
  gap: 1.25rem;
}

.rvm-counter-item {
  padding-left: 1.25rem;
  border-left: 1px solid rgba(255, 255, 255, 0.16);
}

.rvm-counter-item:first-child {
  padding-left: 0;
  border-left: none;
}

.rvm-counter-label {
  font-size: 0.74rem;
  color: #B4C9B8;
  line-height: 1.2;
}

.rvm-counter-val {
  font-size: 1.15rem;
  font-weight: 700;
  color: #FFFFFF;
  line-height: 1.25;
}

/* Tombol & Dropzone */
[data-testid="stFileUploaderDropzone"] {
  background-color: var(--surface);
  border: 1.5px dashed var(--spruce);
  border-radius: 8px;
}

.stButton > button {
  background-color: var(--spruce);
  color: #FFFFFF;
  border: 1px solid var(--pine-deep);
  border-radius: 6px;
  font-weight: 600;
  transition: background-color 0.15s ease;
}

.stButton > button:hover {
  background-color: var(--pine-deep);
  color: #FFFFFF;
}

.stButton > button:focus-visible {
  outline: 2px solid var(--fern);
  outline-offset: 2px;
}

/* Segmented navigation */
div[data-testid="stSegmentedControl"] {
  margin-bottom: 0.75rem;
}

/* Video WebRTC responsif */
video {
  width: 100% !important;
  height: auto !important;
  max-height: 62vh;
  border-radius: 8px;
  background-color: #0E1C14;
}

/* Panel Hasil RVM */
.rvm-result {
  background-color: var(--surface);
  border: 1px solid var(--sage-line);
  border-left: 4px solid var(--fern);
  border-radius: 8px;
  padding: 1.05rem 1.2rem;
  margin-bottom: 0.75rem;
}

.rvm-result.rejected {
  border-left-color: var(--ochre);
}

.rvm-result-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 0.75rem;
  margin-bottom: 0.35rem;
}

.rvm-result-cat {
  font-size: 1.38rem;
  font-weight: 700;
  color: var(--pine-deep);
  line-height: 1.2;
}

.rvm-pill {
  font-size: 0.76rem;
  font-weight: 600;
  padding: 0.2rem 0.55rem;
  border-radius: 4px;
  background-color: #E3F0E6;
  color: var(--pine-deep);
  white-space: nowrap;
}

.rvm-pill.rejected {
  background-color: var(--ochre-bg);
  color: var(--ochre);
}

.rvm-result-sub {
  font-size: 0.88rem;
  color: var(--ink-muted);
  margin-bottom: 0.85rem;
}

.rvm-facts {
  display: flex;
  flex-wrap: wrap;
  gap: 1.15rem;
  padding: 0.65rem 0;
  border-top: 1px solid var(--moss-wash);
  border-bottom: 1px solid var(--moss-wash);
  margin-bottom: 0.85rem;
}

.rvm-fact-label {
  font-size: 0.74rem;
  color: var(--ink-muted);
}

.rvm-fact-val {
  font-size: 0.94rem;
  font-weight: 600;
  color: var(--pine-deep);
}

/* Progress bar probabilitas & bin */
.bar-row {
  margin-bottom: 0.45rem;
}

.bar-head {
  display: flex;
  justify-content: space-between;
  font-size: 0.82rem;
  margin-bottom: 0.16rem;
}

.bar-name {
  font-weight: 500;
  color: var(--ink);
}

.bar-val {
  color: var(--spruce);
  font-weight: 600;
}

.bar-track {
  width: 100%;
  height: 7px;
  background-color: var(--moss-wash);
  border-radius: 4px;
  overflow: hidden;
}

.bar-fill {
  height: 100%;
  background-color: var(--fern);
  border-radius: 4px;
}

.bar-fill.muted {
  background-color: #8EA893;
}

.bar-fill.warn {
  background-color: var(--ochre);
}

.sidebar-model-line {
  font-size: 0.82rem;
  color: var(--ink-muted);
  line-height: 1.5;
  padding-top: 0.4rem;
}

/* Responsif tablet & ponsel */
@media (max-width: 768px) {
  .block-container {
    padding-top: 0.65rem;
    padding-left: 0.85rem;
    padding-right: 0.85rem;
  }

  .rvm-header {
    padding: 0.85rem 1rem;
  }

  .rvm-counters {
    width: 100%;
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.5rem;
    border-top: 1px solid rgba(255, 255, 255, 0.14);
    padding-top: 0.65rem;
  }

  .rvm-counter-item {
    padding-left: 0;
    border-left: none;
  }

  .rvm-result-cat {
    font-size: 1.2rem;
  }
}
</style>
"""


def clean_html(markup: str) -> str:
    """Hapus indentasi dan baris kosong agar Markdown tidak menganggap HTML sebagai blok kode."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def inject_styles() -> None:
    """Suntikkan stylesheet utama ke halaman Streamlit."""
    st.markdown(RVM_CSS, unsafe_allow_html=True)


def format_class_display(class_name: str) -> str:
    """Format nama kelas dataset ke label Indonesia ringkas."""
    group, detail = describe(class_name)
    if class_name.startswith("Bottle_") and detail:
        return f"{group} {detail}"
    if class_name == "Can":
        return "Kaleng"
    if class_name == "Reject":
        return "Kosong / Non-kemasan"
    return class_name


def render_header(state: BinState) -> None:
    """Render header hijau hutan ringkas dengan metrik sesi aktif."""
    markup = clean_html(
        f"""
        <div class="rvm-header">
          <div>
            <div class="rvm-brand-title">Rimba RVM</div>
            <div class="rvm-brand-sub">Pemilahan botol dan kaleng otomatis</div>
          </div>
          <div class="rvm-counters">
            <div class="rvm-counter-item">
              <div class="rvm-counter-label">Botol</div>
              <div class="rvm-counter-val">{state.plastic_count}</div>
            </div>
            <div class="rvm-counter-item">
              <div class="rvm-counter-label">Kaleng</div>
              <div class="rvm-counter-val">{state.metal_count}</div>
            </div>
            <div class="rvm-counter-item">
              <div class="rvm-counter-label">Poin</div>
              <div class="rvm-counter-val">{state.total_points}</div>
            </div>
          </div>
        </div>
        """
    )
    st.markdown(markup, unsafe_allow_html=True)


def build_decision_html(
    preds: list[tuple[str, float]],
    decision: RVMDecision,
) -> str:
    """Bangun HTML panel keputusan RVM tanpa indentasi Markdown."""
    card_cls = "rvm-result" if decision.accepted else "rvm-result rejected"
    pill_cls = "rvm-pill" if decision.accepted else "rvm-pill rejected"
    points_text = f"+{decision.points_awarded}" if decision.accepted else "0"

    bars_html = []
    for idx, (cls_name, prob) in enumerate(preds[:3]):
        pct = min(max(prob * 100.0, 0.0), 100.0)
        fill_cls = "bar-fill" if idx == 0 else "bar-fill muted"
        bars_html.append(
            f'<div class="bar-row">'
            f'<div class="bar-head"><span class="bar-name">{html.escape(format_class_display(cls_name))}</span>'
            f'<span class="bar-val">{pct:.1f}%</span></div>'
            f'<div class="bar-track"><div class="{fill_cls}" style="width: {pct:.1f}%"></div></div>'
            f'</div>'
        )

    return clean_html(
        f"""
        <div class="{card_cls}">
          <div class="rvm-result-head">
            <span class="rvm-result-cat">{html.escape(decision.category)}</span>
            <span class="{pill_cls}">{html.escape(decision.status_label)}</span>
          </div>
          <div class="rvm-result-sub">{html.escape(decision.detail)}</div>
          <div class="rvm-facts">
            <div>
              <div class="rvm-fact-label">Keyakinan</div>
              <div class="rvm-fact-val">{decision.confidence:.1%}</div>
            </div>
            <div>
              <div class="rvm-fact-label">Jalur</div>
              <div class="rvm-fact-val">{html.escape(decision.bin_label)}</div>
            </div>
            <div>
              <div class="rvm-fact-label">Poin</div>
              <div class="rvm-fact-val">{points_text}</div>
            </div>
          </div>
          {''.join(bars_html)}
        </div>
        """
    )


def render_decision_panel(
    preds: list[tuple[str, float]],
    decision: RVMDecision,
) -> None:
    """Render panel keputusan RVM bersih tanpa metadata berlebih."""
    st.markdown(build_decision_html(preds, decision), unsafe_allow_html=True)


def render_bin_progress(title: str, count: int, capacity: int, is_warn: bool = False) -> None:
    """Tampilkan indikator kapasitas kompartemen penampung RVM."""
    pct = min(100.0, (count / max(capacity, 1)) * 100.0)
    fill_cls = "bar-fill warn" if (is_warn or pct >= 85.0) else "bar-fill"
    markup = clean_html(
        f"""
        <div class="bar-row">
          <div class="bar-head">
            <span class="bar-name">{html.escape(title)}</span>
            <span class="bar-val">{count} / {capacity} ({pct:.0f}%)</span>
          </div>
          <div class="bar-track">
            <div class="{fill_cls}" style="width: {pct:.1f}%"></div>
          </div>
        </div>
        """
    )
    st.markdown(markup, unsafe_allow_html=True)


def build_dist_bars_html(counts: dict[str, int]) -> str:
    """Bangun HTML bar distribusi dataset tanpa indentasi Markdown."""
    max_count = max(counts.values()) if counts else 1
    rows = []
    for cls_name, cnt in counts.items():
        pct = (cnt / max_count) * 100.0
        rows.append(
            f'<div class="bar-row">'
            f'<div class="bar-head"><span class="bar-name">{html.escape(format_class_display(cls_name))}</span>'
            f'<span class="bar-val">{cnt} gambar</span></div>'
            f'<div class="bar-track"><div class="bar-fill" style="width: {pct:.1f}%"></div></div>'
            f'</div>'
        )
    return clean_html("\n".join(rows))
