"""Unit tests for automatic bottle/can capture detector and image inference."""

import unittest

import cv2
import numpy as np
from PIL import Image

import core
from camera_engine import AutoCaptureDetector, draw_rvm_overlay
from rvm_logic import RVMConfig


class TestAutoCaptureDetector(unittest.TestCase):
    def test_triggers_capture_after_consecutive_valid_detections(self) -> None:
        preds_seq = iter(
            [
                [("Can", 0.91), ("Bottle_50cl", 0.05)],
                [("Can", 0.94), ("Bottle_50cl", 0.04)],
            ]
        )
        detector = AutoCaptureDetector(
            predict_fn=lambda _bgr: next(preds_seq),
            confirm_frames=2,
            cooldown_sec=3.0,
        )
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame.setflags(write=False)
        cfg = RVMConfig(confidence_threshold=0.55)

        ev1 = detector.process_frame(frame, cfg, now_ts=10.0)
        self.assertFalse(ev1.triggered)
        self.assertIsNone(ev1.captured_rgb)
        self.assertEqual(ev1.decision.category, "Kaleng Logam")

        ev2 = detector.process_frame(frame, cfg, now_ts=10.4)
        self.assertTrue(ev2.triggered)
        self.assertIsNotNone(ev2.captured_rgb)
        self.assertEqual(ev2.captured_rgb.shape, (240, 320, 3))
        self.assertEqual(ev2.decision.category, "Kaleng Logam")

    def test_does_not_trigger_on_reject_or_low_confidence(self) -> None:
        preds_seq = iter(
            [
                [("Reject", 0.95)],
                [("Bottle_50cl", 0.35)],
                [("Can", 0.88)],  # 1st valid only (need 2)
            ]
        )
        detector = AutoCaptureDetector(
            predict_fn=lambda _bgr: next(preds_seq),
            confirm_frames=2,
            cooldown_sec=3.0,
        )
        frame = np.zeros((180, 240, 3), dtype=np.uint8)
        cfg = RVMConfig(confidence_threshold=0.55)

        for idx in range(3):
            ev = detector.process_frame(frame, cfg, now_ts=1.0 + idx)
            self.assertFalse(ev.triggered)
            self.assertIsNone(ev.captured_rgb)

    def test_respects_cooldown_before_second_capture(self) -> None:
        detector = AutoCaptureDetector(
            predict_fn=lambda _bgr: [("Bottle_150cl", 0.93)],
            confirm_frames=2,
            cooldown_sec=3.0,
        )
        frame = np.zeros((180, 240, 3), dtype=np.uint8)
        cfg = RVMConfig(confidence_threshold=0.55)

        self.assertFalse(detector.process_frame(frame, cfg, now_ts=10.0).triggered)
        self.assertTrue(detector.process_frame(frame, cfg, now_ts=10.3).triggered)

        # Within 3.0s cooldown -> must not trigger again
        self.assertFalse(detector.process_frame(frame, cfg, now_ts=11.0).triggered)
        self.assertFalse(detector.process_frame(frame, cfg, now_ts=12.5).triggered)

        # After cooldown elapses, needs 2 consecutive detections again
        self.assertFalse(detector.process_frame(frame, cfg, now_ts=13.5).triggered)
        self.assertTrue(detector.process_frame(frame, cfg, now_ts=13.9).triggered)

    def test_draw_overlay_handles_tiny_and_empty_frames(self) -> None:
        tiny = np.zeros((32, 40, 3), dtype=np.uint8)
        out_tiny = draw_rvm_overlay(tiny, None)
        self.assertEqual(out_tiny.shape, tiny.shape)

        empty = np.zeros((0, 0, 3), dtype=np.uint8)
        out_empty = draw_rvm_overlay(empty, None)
        self.assertEqual(out_empty.shape, empty.shape)

    def test_predict_bgr_matches_pil_predict_on_sample_can(self) -> None:
        sample_path = "dataset/Can/0218084110.jpg"
        model, class_names, meta = core.load_model()
        bgr = cv2.imread(sample_path)
        pil_img = Image.open(sample_path)

        preds_bgr = core.predict_bgr(model, bgr, class_names, img_size=meta["img_size"])
        preds_pil = core.predict(model, pil_img, class_names, img_size=meta["img_size"])

        self.assertEqual(preds_bgr[0][0], "Can")
        self.assertEqual(preds_pil[0][0], "Can")
        self.assertGreater(preds_bgr[0][1], 0.85)


if __name__ == "__main__":
    unittest.main()
