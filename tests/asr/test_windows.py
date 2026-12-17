from __future__ import annotations

import unittest

from actor_voice_id.asr.windows import SAMPLE_RATE, WindowSpec, plan_windows


class PlanWindowsTests(unittest.TestCase):
    def test_plan_windows_covers_interval_with_bounded_overlap(self) -> None:
        windows = plan_windows(10.0, 100.0, 30.0, 5.0)
        self.assertGreaterEqual(len(windows), 3)
        self.assertEqual(windows[0].start_sample, 10 * SAMPLE_RATE)
        self.assertEqual(windows[-1].end_sample, 100 * SAMPLE_RATE)
        for idx, window in enumerate(windows):
            self.assertLessEqual(window.duration_seconds, 30.0 + 1e-9)
            self.assertGreater(window.samples, 0)
            if idx:
                self.assertEqual(window.start_sample, windows[idx - 1].start_sample + 25 * SAMPLE_RATE)
                overlap = windows[idx - 1].end_sample - window.start_sample
                self.assertGreaterEqual(overlap, 5 * SAMPLE_RATE)
        short = plan_windows(0.0, 4.0, 30.0, 5.0)
        self.assertEqual(len(short), 1)
        self.assertEqual(short[0].samples, 4 * SAMPLE_RATE)

    def test_plan_windows_rejects_invalid(self) -> None:
        with self.assertRaises(ValueError):
            plan_windows(-1.0, 5.0)
        with self.assertRaises(ValueError):
            plan_windows(5.0, 5.0)
        with self.assertRaises(ValueError):
            plan_windows(0.0, 5.0, window_seconds=0.0)
        with self.assertRaises(ValueError):
            plan_windows(0.0, 5.0, window_seconds=31.0)
        with self.assertRaises(ValueError):
            plan_windows(0.0, 5.0, window_seconds=10.0, overlap_seconds=10.0)
        with self.assertRaises(ValueError):
            plan_windows(0.0, 5.0, window_seconds=10.0, overlap_seconds=-1.0)

    def test_plan_windows_rejects_non_16khz_sample_rates(self) -> None:
        for sample_rate in (0, 8_000, 44_100, 48_000):
            with self.subTest(sample_rate=sample_rate):
                with self.assertRaisesRegex(ValueError, "sample_rate must be 16000"):
                    plan_windows(0.0, 5.0, sample_rate=sample_rate)
        self.assertEqual(
            plan_windows(0.0, 5.0, sample_rate=SAMPLE_RATE),
            plan_windows(0.0, 5.0),
        )

    def test_window_spec_duration_uses_sample_rate(self) -> None:
        window = WindowSpec(0, 0.0, 30.0, 0, 480_000, 480_000)
        self.assertEqual(window.duration_seconds, 30.0)


if __name__ == "__main__":
    unittest.main()
