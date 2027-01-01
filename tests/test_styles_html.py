"""Regression tests ensuring rendered HTML never triggers Markdown code blocks."""

import unittest

from rvm_logic import RVMDecision
from styles import build_decision_html, build_dist_bars_html, clean_html


class TestHtmlRendering(unittest.TestCase):
    def _assert_no_markdown_codeblock(self, html_text: str) -> None:
        for idx, line in enumerate(html_text.splitlines(), start=1):
            self.assertNotEqual(line.strip(), "", f"Blank line found at line {idx}")
            leading_spaces = len(line) - len(line.lstrip(" "))
            self.assertLess(
                leading_spaces,
                4,
                f"Line {idx} has {leading_spaces} leading spaces (triggers Markdown code block): {line!r}",
            )

    def test_clean_html_removes_indentation_and_blank_lines(self) -> None:
        raw = """
        <div class="box">

            <span>Hello</span>
        </div>
        """
        cleaned = clean_html(raw)
        self._assert_no_markdown_codeblock(cleaned)
        self.assertIn('<div class="box">', cleaned)

    def test_decision_panel_html_has_no_indented_lines(self) -> None:
        decision = RVMDecision(
            accepted=True,
            status_label="DITERIMA",
            category="Botol Plastik",
            detail="Ukuran 150 cl",
            raw_class="Bottle_150cl",
            confidence=0.613,
            points_awarded=20,
            bin_key="plastic",
            bin_label="Kompartemen Botol",
            actuator_command="GATE_PLASTIC",
            reason="Valid",
        )
        preds = [("Bottle_150cl", 0.613), ("Bottle_100cl", 0.124), ("Bottle_50cl", 0.08)]
        markup = build_decision_html(preds, decision)
        self._assert_no_markdown_codeblock(markup)
        self.assertIn("Botol 150 cl", markup)
        self.assertIn("61.3%", markup)

    def test_dist_bars_html_has_no_indented_lines(self) -> None:
        markup = build_dist_bars_html({"Bottle_150cl": 439, "Can": 57})
        self._assert_no_markdown_codeblock(markup)
        self.assertIn("439 gambar", markup)


if __name__ == "__main__":
    unittest.main()

