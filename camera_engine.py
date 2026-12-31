"""Automatic bottle/can capture detector and camera preview overlay."""

import time
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from rvm_logic import RVMConfig, RVMDecision, evaluate_item

PredictFn = Callable[[np.ndarray], list[tuple[str, float]]]


@dataclass(frozen=True)
class AutoCaptureEvent:
    """Result of evaluating a single camera frame for automatic capture."""

    decision: RVMDecision
    preds: list[tuple[str, float]]
    captured_rgb: np.ndarray | None
    triggered: bool
    status_text: str


def draw_rvm_overlay(
    img_bgr: np.ndarray,
    decision: RVMDecision | None,
    status_text: str | None = None,
) -> np.ndarray:
    """Draw a clean RVM detection bar onto a writable copy of a BGR frame."""
    if img_bgr.size == 0 or img_bgr.ndim < 2:
        return img_bgr

    canvas = np.ascontiguousarray(img_bgr).copy()
    h, w = canvas.shape[:2]
    if h < 48 or w < 120:
        return canvas

    bar_h = max(44, min(62, int(h * 0.14)))
    margin = 10
    y0 = max(margin, h - bar_h - margin)
    y1 = h - margin
    x0 = margin
    x1 = max(x0 + 20, w - margin)

    if status_text:
        text = status_text
        bg_bgr = (29, 40, 20) if (decision and decision.accepted) else (36, 48, 42)
        accent_bgr = (92, 196, 118) if (decision and decision.accepted) else (160, 185, 165)
    elif decision is None:
        bg_bgr = (29, 40, 20)
        accent_bgr = (140, 178, 145)
        text = "Mencari botol atau kaleng..."
    elif decision.accepted:
        bg_bgr = (29, 40, 20)
        accent_bgr = (92, 196, 118)
        text = f"{decision.category} | {decision.confidence * 100:.0f}%"
    else:
        bg_bgr = (24, 58, 92)
        accent_bgr = (110, 174, 232)
        text = f"Menunggu objek valid ({decision.confidence * 100:.0f}%)"

    overlay = canvas.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), bg_bgr, thickness=-1)
    cv2.addWeighted(overlay, 0.82, canvas, 0.18, 0.0, canvas)
    cv2.rectangle(canvas, (x0, y0), (x0 + 5, y1), accent_bgr, thickness=-1)

    font_scale = max(0.45, min(0.75, w / 860.0))
    text_x = x0 + 16
    text_y = y0 + int((y1 - y0) * 0.64)
    cv2.putText(
        canvas,
        text,
        (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (246, 248, 245),
        2,
        cv2.LINE_AA,
    )
    return canvas


class AutoCaptureDetector:
    """State machine that automatically captures a frame once a valid bottle or can stabilizes."""

    def __init__(
        self,
        predict_fn: PredictFn,
        confirm_frames: int = 2,
        cooldown_sec: float = 3.0,
    ) -> None:
        self._predict_fn = predict_fn
        self._confirm_frames = max(1, int(confirm_frames))
        self._cooldown_sec = max(0.0, float(cooldown_sec))
        self._consecutive_count = 0
        self._last_bin_key: str | None = None
        self._last_trigger_ts: float = -1e9

    def reset(self) -> None:
        """Reset consecutive detection counter."""
        self._consecutive_count = 0
        self._last_bin_key = None

    def process_frame(
        self,
        img_bgr: np.ndarray,
        config: RVMConfig,
        now_ts: float | None = None,
    ) -> AutoCaptureEvent:
        """Classify a frame and trigger capture when a bottle or can is confirmed."""
        now = time.monotonic() if now_ts is None else float(now_ts)
        safe_bgr = np.ascontiguousarray(img_bgr)
        preds = self._predict_fn(safe_bgr)
        decision = evaluate_item(preds, config)

        if (now - self._last_trigger_ts) < self._cooldown_sec:
            remaining = self._cooldown_sec - (now - self._last_trigger_ts)
            self._consecutive_count = 0
            self._last_bin_key = None
            return AutoCaptureEvent(
                decision=decision,
                preds=preds,
                captured_rgb=None,
                triggered=False,
                status_text=f"Jeda {remaining:.1f} dtk sebelum tangkap berikutnya",
            )

        if not decision.accepted:
            self._consecutive_count = 0
            self._last_bin_key = None
            return AutoCaptureEvent(
                decision=decision,
                preds=preds,
                captured_rgb=None,
                triggered=False,
                status_text="Menunggu botol atau kaleng...",
            )

        if decision.bin_key == self._last_bin_key:
            self._consecutive_count += 1
        else:
            self._last_bin_key = decision.bin_key
            self._consecutive_count = 1

        if self._consecutive_count >= self._confirm_frames:
            self._last_trigger_ts = now
            self._consecutive_count = 0
            self._last_bin_key = None
            captured_rgb = cv2.cvtColor(safe_bgr, cv2.COLOR_BGR2RGB).copy()
            return AutoCaptureEvent(
                decision=decision,
                preds=preds,
                captured_rgb=captured_rgb,
                triggered=True,
                status_text=f"Tertangkap: {decision.category} ({decision.confidence * 100:.0f}%)",
            )

        return AutoCaptureEvent(
            decision=decision,
            preds=preds,
            captured_rgb=None,
            triggered=False,
            status_text=(
                f"Memastikan {decision.category} "
                f"({self._consecutive_count}/{self._confirm_frames})..."
            ),
        )
