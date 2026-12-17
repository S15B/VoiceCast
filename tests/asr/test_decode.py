from __future__ import annotations

import array
import importlib.util
import math
import tempfile
import unittest
import wave
from pathlib import Path

from actor_voice_id.asr.windows import plan_windows
from actor_voice_id.audio.decode import _decode_window_live


class DecodeTests(unittest.TestCase):
    def test_live_pyav_decode_synthetic_wav_if_available(self) -> None:
        if importlib.util.find_spec("av") is None or importlib.util.find_spec("numpy") is None:
            self.skipTest("av/numpy not installed")

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "tone.wav"
            rate = 44100
            samples = rate * 2
            values = array.array("h", (int(12000 * math.sin(2 * math.pi * 220 * i / rate)) for i in range(samples)))
            stereo = array.array("h", (v for v in values for _ in (0, 1)))
            with wave.open(str(wav_path), "wb") as handle:
                handle.setnchannels(2)
                handle.setsampwidth(2)
                handle.setframerate(rate)
                handle.writeframes(stereo.tobytes())
            windows = plan_windows(0.4, 1.4, 1.0, 0.0)
            self.assertEqual(len(windows), 1)
            audio = _decode_window_live(wav_path, windows[0])
            self.assertEqual(audio.shape, (16_000,))
            self.assertEqual(str(audio.dtype), "float32")
            self.assertLessEqual(float(abs(audio).max()), 1.0)


if __name__ == "__main__":
    unittest.main()
