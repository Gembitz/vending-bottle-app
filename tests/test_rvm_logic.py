"""Unit tests for RVM sorting rules, point calculation, and bin logging."""

import unittest

from rvm_logic import (
    BinState,
    HardwareBridge,
    RVMConfig,
    evaluate_item,
    record_transaction,
)


class TestRvmLogic(unittest.TestCase):
    def setUp(self) -> None:
        self.config = RVMConfig(
            confidence_threshold=0.55,
            points_small_bottle=10,
            points_large_bottle=20,
            points_can=15,
            bin_capacity=50,
        )

    def test_accepts_can_with_metal_gate(self) -> None:
        decision = evaluate_item([("Can", 0.92), ("Bottle_50cl", 0.08)], self.config)
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.actuator_command, "GATE_METAL")
        self.assertEqual(decision.points_awarded, 15)
        self.assertEqual(decision.bin_key, "metal")

    def test_accepts_large_and_small_bottles_with_distinct_points(self) -> None:
        small = evaluate_item([("Bottle_50cl", 0.88)], self.config)
        large = evaluate_item([("Bottle_150cl", 0.91)], self.config)
        self.assertTrue(small.accepted)
        self.assertTrue(large.accepted)
        self.assertEqual(small.actuator_command, "GATE_PLASTIC")
        self.assertEqual(large.actuator_command, "GATE_PLASTIC")
        self.assertEqual(small.points_awarded, 10)
        self.assertEqual(large.points_awarded, 20)

    def test_rejects_low_confidence_prediction(self) -> None:
        decision = evaluate_item([("Can", 0.42), ("Bottle_50cl", 0.35)], self.config)
        self.assertFalse(decision.accepted)
        self.assertEqual(decision.actuator_command, "GATE_REJECT")
        self.assertEqual(decision.points_awarded, 0)
        self.assertEqual(decision.bin_key, "rejected")

    def test_rejects_empty_box_class(self) -> None:
        decision = evaluate_item([("Reject", 0.95)], self.config)
        self.assertFalse(decision.accepted)
        self.assertEqual(decision.actuator_command, "GATE_REJECT")
        self.assertEqual(decision.points_awarded, 0)

    def test_record_transaction_updates_bins_and_points(self) -> None:
        state = BinState()
        bridge = HardwareBridge()
        d_can = evaluate_item([("Can", 0.95)], self.config)
        d_bot = evaluate_item([("Bottle_100cl", 0.90)], self.config)
        d_rej = evaluate_item([("Reject", 0.90)], self.config)

        record_transaction(state, d_can, "Kamera", bridge)
        record_transaction(state, d_bot, "Unggah", bridge)
        record_transaction(state, d_rej, "Kamera", bridge)

        self.assertEqual(state.metal_count, 1)
        self.assertEqual(state.plastic_count, 1)
        self.assertEqual(state.rejected_count, 1)
        self.assertEqual(state.total_points, 35)
        self.assertEqual(len(state.transactions), 3)


if __name__ == "__main__":
    unittest.main()

