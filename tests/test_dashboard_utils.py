import unittest

from app.dashboard_utils import (
    crossing_direction,
    frame_timestamp_seconds,
    is_allowed_crossing,
)


class CrossingDirectionTests(unittest.TestCase):
    def test_downward_crossing(self):
        self.assertEqual(crossing_direction(90, 110, 100), "down")

    def test_upward_crossing(self):
        self.assertEqual(crossing_direction(110, 90, 100), "up")

    def test_no_crossing(self):
        self.assertIsNone(crossing_direction(80, 90, 100))

    def test_both_direction_allows_both_crossings(self):
        self.assertEqual(is_allowed_crossing(90, 110, 100, "both"), "down")
        self.assertEqual(is_allowed_crossing(110, 90, 100, "both"), "up")

    def test_single_direction_filter(self):
        self.assertEqual(is_allowed_crossing(90, 110, 100, "down"), "down")
        self.assertIsNone(is_allowed_crossing(90, 110, 100, "up"))


class TimestampTests(unittest.TestCase):
    def test_timestamp_uses_source_fps(self):
        self.assertEqual(frame_timestamp_seconds(30, 30), 1.0)

    def test_invalid_fps(self):
        self.assertEqual(frame_timestamp_seconds(30, 0), 0.0)


if __name__ == "__main__":
    unittest.main()
